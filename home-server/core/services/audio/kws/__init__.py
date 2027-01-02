import asyncio
import math
import os
import numpy as np
import threading
import time
from collections import deque

from core.ref import get_app, get_xiaoai, get_xiaozhi, set_kws
from core.services.audio.kws.gating import pause_for, resume_for, should_run_kws
from core.services.audio.kws.sherpa import SherpaOnnx
from core.services.audio.stream import GlobalStream, MyAudio
from core.services.audio.vad.silero import create_silero
from core.services.protocols.typing import AudioConfig, DeviceState
from core.utils.config import ConfigManager
from core.utils.logger import logger
from core.wakeup_session import EventManager

# KWS 必须持有独立的 Silero 实例：VAD 线程常驻运行，同样逐帧调用 Silero，
# 两者共用同一个实例会互相污染流式状态，导致关键词永远匹配不上。
_SileroKw = create_silero()

# Watchdog safety margins: normal KWS frames arrive every 32 ms, so 8 s is
# >250 frames of slack and only fires when the input stream is truly stalled.
_KWS_WATCHDOG_NO_FRAME_SEC = 8.0
_KWS_WATCHDOG_RECOVER_COOLDOWN_SEC = 20.0
_KWS_STALE_PAUSE_SEC = 30.0


class _KWS:
    def __init__(self):
        set_kws(self)
        self.config_manager = ConfigManager.instance()
        self.vad_threshold = 0.10
        self.echo_vad_threshold = 0.70
        self.playback_kws_threshold = 0.30
        self.near_end_min_db = 0.0
        self.keywords_threshold = 0.20
        # Owner-aware pause + barge-watch (playback wake-word) state.
        self._pause_owners = set()
        self.paused = False
        self.barge_watch = False
        # Wake Lease remote suppression (set by lx06_wake_lease watcher).
        self.remote_suppressed = False
        self.remote_suppress_reason = ""
        self.remote_suppress_until = 0.0
        # After a wake-word hit, ignore frames briefly so the same utterance
        # cannot dispatch duplicate wakeups while the session is being torn down.
        self._wake_cooldown_until = 0.0

        # VAD 状态变量
        self.vad_active = False
        self._segment_playback = False  # current speech segment began in playback
        self.vad_speech_frames = 0  # 语音帧计数
        self.vad_silence_frames = 0  # 静音帧计数
        self.vad_min_silence_frames = 15  # 静默超过该帧数则判定为说完
        self.vad_start_time = time.time()
        self.last_wakeup = None
        self._utt_sq_sum = 0.0
        self._utt_frames = 0
        self._utt_max_vad = 0.0
        self._trace_next = 0.0
        self._trace_last_echo = None
        self._trace_last_vad = None
        self._trace_kws_calls = 0
        self._trace_kws_results = 0
        self._trace_preroll_discarded = 0
        # ~768 ms pre-roll (24 x 32 ms) fed to the playback spotter when VAD
        # finally marks a speech onset; Silero's high echo threshold can lag
        # or clip the first "你好", which otherwise breaks the keyword.
        # 24 frames covers a ~0.6 s VAD onset delay; longer buffers tested
        # worse because old echo/startup audio polluted the spotter state.
        self._preroll = deque(maxlen=24)
        # 低开销诊断：默认关闭；仅当容器内 /tmp/kws_diag 存在时输出汇总日志。
        self._diag_on = False
        self._diag_next_check = 0.0
        self._diag_next_summary = 0.0
        self._diag_win_frames = 0
        self._diag_win_gate_frames = 0
        self._diag_win_paused_frames = 0
        self._diag_win_max_vad = 0.0
        self._diag_win_sq_sum = 0.0
        self._diag_seg_pre_frames = 0
        self._diag_seg_kws_start = 0
        self._diag_seg_playback = False
        self._diag_seg_started = False
        self._diag_last_state = None
        self._diag_last_echo = False
        # 看门狗：应监听但无新帧时自动重建本地流并触发设备端 start_recording。
        self._last_valid_frame_ts = 0.0
        self._watchdog_next_tick = 0.0
        self._watchdog_idle_since = 0.0
        self._watchdog_last_recover_ts = 0.0
        self._pause_watch_since = 0.0
        self._barge_vad_win = deque(maxlen=64)
        self._barge_energy = deque(maxlen=24)
        # Rolling playback KWS stream bank (barge-watch only). A single
        # playback stream carries the long TTS prefix into the decoder; on a
        # cold AEC at ~0.5 s a second fresh stream started near the wake word
        # avoids the missed early-barge boundary. 20 frames ~= 0.64 s,
        # 64 frames ~= 2.05 s; at most 4 streams active.
        self._playback_roll_stride = 20
        self._playback_roll_max_age = 64
        self._playback_roll_spotter = None
        self._playback_roll_streams = []
        self._playback_roll_frame = 0
        self._cap_fp = None
        self._cap_offset = 0
        
        # 设置帧大小为 512 以兼容 Silero VAD
        self.frame_size = 512
        self.sample_rate = 16000
        self.frame_duration_ms = (self.frame_size * 1000) / self.sample_rate  # 32ms per frame

        self.apply_runtime_config()
        self.config_manager.add_reload_listener(self._on_config_reload)

    def apply_runtime_config(self):
        """同步最新 KWS 相关配置。"""
        vad_config = self.config_manager.get_app_config("vad", {})
        self.vad_threshold = vad_config.get("threshold", 0.10)
        kws_config = self.config_manager.get_app_config("kws", {})
        self.keywords_threshold = float(
            kws_config.get("keywords_threshold", 0.20)
        )
        min_silence_ms = kws_config.get("min_silence_duration", 480)
        self.vad_min_silence_frames = int(min_silence_ms / self.frame_duration_ms)
        barge = self.config_manager.get_app_config("barge_in", {})
        self.echo_vad_threshold = float(barge.get("echo_vad_threshold", 0.70))
        self.playback_kws_threshold = float(
            barge.get("playback_kws_threshold", 0.30)
        )
        near_end = barge.get("near_end_min_db", 0.0)
        self.near_end_min_db = None if near_end is None else float(near_end)

    def _prewarm_playback_spotter(self):
        """Build the playback-threshold spotter at startup, not mid-TTS.

        sherpa_onnx.KeywordSpotter construction takes ~1.0 s on the device.
        Building it lazily inside kws() holds the Sherpa lock and freezes the
        KWS thread right at the first playback/early-barge attempt, delaying
        or dropping the start of "你好小满".  Prewarm once before the loop and
        keep the cached spotter across reset(preserve_extra=True).
        """
        base = float(getattr(SherpaOnnx, "base_threshold", 0.20))
        playback = float(self.playback_kws_threshold)
        if abs(playback - base) < 1e-6:
            return
        t0 = time.monotonic()
        silence = bytes(self.frame_size * 2)  # one 512-sample zero frame
        SherpaOnnx.kws(silence, threshold=playback)
        SherpaOnnx.reset(preserve_extra=True)
        logger.info(
            f"[KWS] playback spotter prewarmed (threshold={playback:.2f}, "
            f"{time.monotonic() - t0:.2f}s)",
            module="KWS",
        )

    def _on_config_reload(self, *_args):
        """配置重载后刷新运行时参数。"""
        self.apply_runtime_config()

    # ---- low-overhead diagnostics (off by default: /tmp/kws_diag marker) ----
    def _diag_refresh(self):
        now = time.monotonic()
        if now < self._diag_next_check:
            return
        self._diag_next_check = now + 1.0
        self._diag_on = os.path.exists("/tmp/kws_diag")
        if not self._diag_on:
            self._diag_reset_window()

    def _diag_reset_window(self):
        self._diag_win_frames = 0
        self._diag_win_gate_frames = 0
        self._diag_win_paused_frames = 0
        self._diag_win_max_vad = 0.0
        self._diag_win_sq_sum = 0.0

    def _diag_log_summary(self, noframe=False):
        frames = int(getattr(self, "_diag_win_frames", 0) or 0)
        sq = float(getattr(self, "_diag_win_sq_sum", 0.0) or 0.0)
        rms_db = (
            10.0 * math.log10(sq / frames)
            if frames > 0 and sq > 1e-12 else -120.0
        )
        logger.info(
            f"[KWS-Diag] alive samples={GlobalStream.samples} "
            f"gate_frames={self._diag_win_gate_frames} "
            f"paused_frames={self._diag_win_paused_frames} "
            f"remote={int(self._is_remote_suppressed())} "
            f"owners={len(self._pause_owners)} state={self._diag_last_state} "
            f"echo={int(bool(self._diag_last_echo))} "
            f"max_vad={self._diag_win_max_vad:.3f} rms_db={rms_db:.1f} "
            f"pre={len(self._preroll)} vactive={int(self.vad_active)} "
            f"noframe={int(noframe)}",
            module="KWS",
        )
        self._diag_reset_window()

    def _diag_noframe_tick(self):
        self._diag_refresh()
        if not self._diag_on:
            return
        now = time.monotonic()
        if now < self._diag_next_summary:
            return
        self._diag_next_summary = now + 2.0
        self._diag_log_summary(noframe=True)

    def _diag_frame_tick(self, frames, gate, state, barge_watch,
                         barge_ready, echo_active, speech_prob):
        self._diag_refresh()
        if not self._diag_on:
            return
        self._diag_win_frames += 1
        if gate:
            self._diag_win_gate_frames += 1
        if self.paused:
            self._diag_win_paused_frames += 1
        if speech_prob is not None:
            self._diag_win_max_vad = max(
                self._diag_win_max_vad, float(speech_prob or 0.0)
            )
        try:
            _s = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            self._diag_win_sq_sum += float(np.mean(_s * _s))
        except Exception:
            pass
        self._diag_last_state = state
        self._diag_last_echo = echo_active
        now = time.monotonic()
        if now >= self._diag_next_summary:
            self._diag_next_summary = now + 2.0
            self._diag_log_summary(noframe=False)

    def _diag_segment_end(self, kind, text="", playback=False, extra=""):
        if not self._diag_seg_started:
            return
        frames = max(1, int(getattr(self, "_utt_frames", 0) or 0))
        sq = max(float(getattr(self, "_utt_sq_sum", 0.0) or 0.0), 1e-12)
        rms_db = 10.0 * math.log10(sq / frames)
        kws_calls = max(
            0, int(self._trace_kws_calls) - int(self._diag_seg_kws_start)
        )
        logger.info(
            f"[KWS-Diag] {kind} text='{text}' frames={frames} "
            f"pre={self._diag_seg_pre_frames} rms_db={rms_db:.1f} "
            f"max_vad={float(getattr(self, '_utt_max_vad', 0.0) or 0.0):.3f} "
            f"kws_calls={kws_calls} playback={int(bool(playback))} {extra}",
            module="KWS",
        )
        self._diag_seg_started = False
        self._diag_seg_pre_frames = 0
        self._diag_seg_kws_start = 0
        self._diag_seg_playback = False

    # ---- watchdog: recover a stalled KWS reader without manual restart ----
    def _conversation_in_progress(self):
        try:
            for attr in (
                "_openclaw_controller", "_openai_controller",
                "_qwenpaw_controller", "_t3_controller",
            ):
                if getattr(EventManager, attr, None) is not None:
                    return True
            for attr in (
                "_openclaw_task", "_openai_task",
                "_qwenpaw_task", "_t3_conversation_task",
            ):
                task = getattr(EventManager, attr, None)
                if task is not None and not task.done():
                    return True
            fut = getattr(EventManager, "_xiaozhi_future", None)
            if fut is not None and not fut.done():
                return True
            return False
        except Exception:
            # Fail safe: never touch audio streams if state cannot be verified.
            return True

    def _idle_listen_condition(self):
        try:
            xiaozhi = get_xiaozhi()
            state = xiaozhi.device_state if xiaozhi else None
            xiaoai = get_xiaoai()
            barge_ready = bool(xiaoai and xiaoai.barge_in_ready())
            if self._is_remote_suppressed():
                return False
            if self.paused or bool(getattr(self, "barge_watch", False)):
                return False
            return bool(
                self._should_run_kws(state, False, barge_ready, False)
            )
        except Exception:
            return False

    def _watchdog_log_start_recording(self, ok, detail=""):
        if ok:
            logger.info(
                f"[KWS-Watchdog] device start_recording scheduled {detail}",
                module="KWS",
            )
        else:
            logger.warning(
                f"[KWS-Watchdog] device start_recording unavailable {detail}",
                module="KWS",
            )

    async def _watchdog_restart_recording(self):
        import open_xiaoai_server
        await open_xiaoai_server.start_recording()
        self._watchdog_log_start_recording(True, "ok")

    def _recover_stalled_input(self, reason):
        now = time.monotonic()
        self._watchdog_last_recover_ts = now
        self._watchdog_idle_since = 0.0
        self._last_valid_frame_ts = now
        logger.warning(
            f"[KWS-Watchdog] recovering stalled input: {reason}",
            module="KWS",
        )
        try:
            self.vad_active = False
            self._segment_playback = False
            self.vad_silence_frames = 0
            self._preroll.clear()
            self._diag_seg_started = False
            self._reset_playback_roll_spotter()
        except Exception as exc:
            logger.warning(
                f"[KWS-Watchdog] state reset error: {type(exc).__name__}: {exc}",
                module="KWS",
            )
        try:
            self.stream.stop_stream()
            self.stream.clear_input()
            self.stream.start_stream()
            logger.info("[KWS-Watchdog] local stream rebuilt", module="KWS")
        except Exception as exc:
            logger.error(
                f"[KWS-Watchdog] stream rebuild failed: {type(exc).__name__}: {exc}",
                module="KWS",
            )
        try:
            SherpaOnnx.reset(preserve_extra=True)
        except Exception as exc:
            logger.warning(
                f"[KWS-Watchdog] KWS reset error: {type(exc).__name__}: {exc}",
                module="KWS",
            )
        try:
            app = get_app()
            xiaoai = get_xiaoai()
            loop = app.loop if app else getattr(xiaoai, "async_loop", None)
            if loop is not None and loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self._watchdog_restart_recording(), loop
                )
            else:
                self._watchdog_log_start_recording(False, "loop not running")
        except Exception as exc:
            logger.error(
                f"[KWS-Watchdog] start_recording schedule failed: "
                f"{type(exc).__name__}: {exc}",
                module="KWS",
            )

    def _watchdog_tick(self, now, idle_listen):
        if now < self._watchdog_next_tick:
            return
        self._watchdog_next_tick = now + 0.5
        conv_active = self._conversation_in_progress()
        if self.paused:
            if self._pause_watch_since <= 0:
                self._pause_watch_since = now
            if (not conv_active
                    and now - self._pause_watch_since >= _KWS_STALE_PAUSE_SEC):
                logger.warning(
                    f"[KWS-Watchdog] clearing stale pause_owners="
                    f"{len(self._pause_owners)} after "
                    f"{now - self._pause_watch_since:.1f}s with no active session",
                    module="KWS",
                )
                self._pause_owners.clear()
                self.paused = False
                self.barge_watch = False
                self._pause_watch_since = 0.0
                idle_listen = self._idle_listen_condition()
        else:
            self._pause_watch_since = 0.0
        if not idle_listen or conv_active:
            self._watchdog_idle_since = 0.0
            return
        if self._watchdog_idle_since <= 0:
            self._watchdog_idle_since = now
        last_activity = max(self._last_valid_frame_ts, self._watchdog_idle_since)
        stalled = now - last_activity
        if stalled < _KWS_WATCHDOG_NO_FRAME_SEC:
            return
        if now - self._watchdog_last_recover_ts < _KWS_WATCHDOG_RECOVER_COOLDOWN_SEC:
            return
        self._recover_stalled_input(
            f"no_frame_for={stalled:.1f}s idle_listen=1"
        )

    def start(self):
        self.audio = MyAudio.create()
        self.stream = self.audio.open(
            format=AudioConfig.FORMAT,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=AudioConfig.FRAME_SIZE,
            start=True,
        )

        # 启动 KWS 服务
        self.paused = bool(getattr(self, "_pause_owners", set()))
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        config = ConfigManager.instance()
        keywords_score = config.get_app_config("kws.keywords_score", 2.0)
        keywords_threshold = config.get_app_config("kws.keywords_threshold", 0.2)
        min_silence_ms = config.get_app_config("kws.min_silence_duration", 480)
        logger.kws_event("关键词唤醒服务启动", f"关键词:[score:{keywords_score}, threshold:{keywords_threshold}], VAD:[threshold:{self.vad_threshold}, min_silence:{min_silence_ms}ms]")

    def get_file_path(self, file_name: str):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, "../../../models", file_name)

    def pause(self, owner="default"):
        """Pause KWS for a named owner; nested/overlapping pauses are safe."""
        self.paused = pause_for(self._pause_owners, owner)

    def resume(self, owner="default"):
        """Release one pause owner; only unpause when no owner remains."""
        self.paused = resume_for(self._pause_owners, owner)

    def set_remote_suppressed(self, suppressed, reason="", until=None, ttl=None):
        """Hard-gate local KWS while another room owns the Wake Lease.

        until is a time.monotonic() deadline computed by the watcher; ttl is a
        fallback relative duration. Expiry is defensive (arbiter polling also
        clears it); never suppress longer than 60s without a fresh update.
        """
        now = time.monotonic()
        if suppressed:
            if until is None:
                until = now + float(ttl if ttl is not None else 15.0)
            until = min(float(until), now + 60.0)
            changed = (not self.remote_suppressed) or (reason != self.remote_suppress_reason)
            self.remote_suppressed = True
            self.remote_suppress_reason = str(reason or "")
            self.remote_suppress_until = until
            if changed:
                print(
                    f"[KWS][WakeLease] remote_suppressed=1 reason={self.remote_suppress_reason} "
                    f"ttl={max(0.0, until - now):.2f}s",
                    flush=True,
                )
        else:
            changed = self.remote_suppressed
            self.remote_suppressed = False
            self.remote_suppress_reason = str(reason or "")
            self.remote_suppress_until = 0.0
            if changed:
                print(
                    f"[KWS][WakeLease] remote_suppressed=0 reason={self.remote_suppress_reason or 'released'}",
                    flush=True,
                )

    def _is_remote_suppressed(self):
        if not getattr(self, "remote_suppressed", False):
            return False
        until = float(getattr(self, "remote_suppress_until", 0.0) or 0.0)
        if until and time.monotonic() >= until:
            self.remote_suppressed = False
            self.remote_suppress_until = 0.0
            print("[KWS][WakeLease] remote_suppressed=0 reason=ttl_expired", flush=True)
            return False
        return True

    def _reset_playback_roll_spotter(self):
        """Drop all rolling playback streams safely from any thread."""
        try:
            with SherpaOnnx._lock:
                self._playback_roll_spotter = None
                self._playback_roll_streams = []
                self._playback_roll_frame = 0
        except Exception:
            self._playback_roll_spotter = None
            self._playback_roll_streams = []
            self._playback_roll_frame = 0

    def _playback_roll_kws(self, frames):
        """Decode one cleaned frame through staggered playback KWS streams.

        Why: when AEC is still cold, the leading ~0.5 s of echo pollutes the
        single playback stream. The same cleaned wake audio that misses from
        frame 0 matches a fresh stream started around 0.3-0.6 s. Keep a small
        bank (stride 0.64 s, max age 2.05 s, <=4 streams) so one stream has a
        short echo prefix; retire old streams to keep CPU near one-spotter cost.
        Results from any stream are returned; the winning stream is reset.
        """
        try:
            with SherpaOnnx._lock:
                spotter = self._playback_roll_spotter
                if spotter is None or not self._playback_roll_streams:
                    if spotter is None:
                        spotter, _ = SherpaOnnx._extra(self.playback_kws_threshold)
                        self._playback_roll_spotter = spotter
                    self._playback_roll_frame = 0
                    self._playback_roll_streams = [[spotter.create_stream(), 0]]
                idx = self._playback_roll_frame
                if idx > 0 and idx % self._playback_roll_stride == 0:
                    self._playback_roll_streams.append(
                        [spotter.create_stream(), idx]
                    )
                self._playback_roll_streams = [
                    ent for ent in self._playback_roll_streams
                    if idx - ent[1] <= self._playback_roll_max_age
                ]
                self._playback_roll_frame = idx + 1
                samples = np.frombuffer(frames, dtype=np.int16).astype(
                    np.float32
                ) / 32768.0
                for ent in self._playback_roll_streams:
                    stream = ent[0]
                    stream.accept_waveform(16000, samples)
                    while spotter.is_ready(stream):
                        spotter.decode_stream(stream)
                        result = spotter.get_result(stream)
                        if result:
                            spotter.reset_stream(stream)
                            return result.lower()
            return None
        except Exception:
            return None

    def resume_for_barge(self):
        """Allow KWS to listen for the wake word during playback.

        Deliberately independent of the conversation owner's pause: while the
        OpenClaw TTS is playing the session is paused for normal listening, but
        barge-watch still lets a real near-end wake word through as long as
        the loopback/AEC is healthy (checked every frame via barge_in_ready).
        """
        self.barge_watch = True
        self.vad_active = False
        self._segment_playback = False
        self.vad_silence_frames = 0
        self._trace_last_echo = None
        self._trace_last_vad = None
        self._trace_next = 0.0
        self._preroll.clear()
        self._barge_vad_win.clear()
        self._barge_energy.clear()
        self._reset_playback_roll_spotter()
        self._close_capture()
        self._trace_event("resume_for_barge")
        try:
            # Recreate streams but keep cached spotters (including the lazily
            # built playback-threshold spotter) to avoid reloading models on
            # every TTS turn.
            SherpaOnnx.reset(preserve_extra=True)
        except TypeError:
            SherpaOnnx.reset()
        except Exception:
            pass

    def pause_after_barge(self):
        self.barge_watch = False
        self.vad_active = False
        self._segment_playback = False
        self.vad_silence_frames = 0
        self._preroll.clear()
        self._barge_vad_win.clear()
        self._barge_energy.clear()
        self._reset_playback_roll_spotter()
        self._close_capture()
        self._trace_event("pause_after_barge")

    def _trace_on(self) -> bool:
        return os.path.exists("/tmp/barge_trace")

    def _trace_event(self, msg: str):
        if self._trace_on():
            logger.info(f"[BargeTrace] {msg}", module="KWS")

    def _capture_frame(self, frames: bytes):
        """Optional raw cleaned-mic capture for offline replay.

        Enabled only while /tmp/barge_capture exists; appends the exact S16LE
        16 kHz frames the KWS loop sees to /tmp/barge_cleaned.pcm.
        """
        try:
            if not os.path.exists("/tmp/barge_capture"):
                if self._cap_fp is not None:
                    self._cap_fp.close()
                    self._cap_fp = None
                    with open("/tmp/barge_capture_meta.log", "a") as f:
                        f.write(f"END {time.time():.3f} {self._cap_offset}\n")
                return
            if self._cap_fp is None:
                self._cap_fp = open("/tmp/barge_cleaned.pcm", "ab", buffering=0)
                with open("/tmp/barge_capture_meta.log", "a") as f:
                    f.write(f"START {time.time():.3f} {self._cap_offset}\n")
            self._cap_fp.write(frames)
            self._cap_offset += len(frames)
        except Exception:
            pass

    def _close_capture(self):
        if self._cap_fp is not None:
            try:
                self._cap_fp.close()
            except Exception:
                pass
            self._cap_fp = None
            try:
                with open("/tmp/barge_capture_meta.log", "a") as f:
                    f.write(f"END {time.time():.3f} {self._cap_offset}\n")
            except Exception:
                pass

    def _maybe_trace(self, state, barge_watch, barge_ready, echo_active,
                     speech_prob, is_speech, xiaoai, gate):
        """Temporary INFO trace, enabled only while /tmp/barge_trace exists."""
        if not self._trace_on():
            return
        if not (barge_watch or echo_active):
            return
        now = time.monotonic()
        vad_active = bool(self.vad_active)
        changed = (
            self._trace_last_echo != echo_active
            or self._trace_last_vad != vad_active
            or self._trace_next == 0.0
        )
        if not changed and now < self._trace_next:
            return
        self._trace_next = now + 0.25
        self._trace_last_echo = echo_active
        self._trace_last_vad = vad_active
        echo_until = getattr(xiaoai, "echo_until", -1) if xiaoai else -1
        echo_ahead = echo_until - GlobalStream.samples
        pending = 0
        try:
            pending = (len(self.stream.input_bytes) - self.stream._read_offset) // 2
        except Exception:
            pass
        p = "-" if speech_prob is None else f"{float(speech_prob):.3f}"
        logger.info(
            f"[BargeTrace] state={getattr(state, 'name', state)} bw={int(bool(barge_watch))} "
            f"br={int(bool(barge_ready))} gate={int(bool(gate))} ea={int(bool(echo_active))} "
            f"e_ahead={echo_ahead} vad={p} sp={int(bool(is_speech))} "
            f"vad_on={int(vad_active)} seg={int(bool(self._segment_playback))} "
            f"kws_calls={self._trace_kws_calls} kws_hits={self._trace_kws_results} "
            f"extra={len(getattr(SherpaOnnx, '_extra_spotters', {}))} "
            f"roll={len(getattr(self, '_playback_roll_streams', []))} "
            f"vmax={max(self._barge_vad_win) if self._barge_vad_win else 0.0:.3f} "
            f"pending_samples={pending}",
            module="KWS",
        )

    def _prime_kws_preroll(self, frames_list, threshold=None, accept_hits=False):
        """Replay buffered pre-speech frames into the KWS stream.

        For idle (non-playback) segments, a hit completed inside the pre-roll is
        a real wake and is returned to the caller. In playback/echo segments the
        old policy is kept: discard buffered candidates and wait for a live
        frame to confirm, because the buffer may contain TTS echo.
        """
        for buf in frames_list:
            self._trace_kws_calls += 1
            try:
                result = (
                    SherpaOnnx.kws(buf, threshold=threshold)
                    if threshold is not None
                    else SherpaOnnx.kws(buf)
                )
                if result:
                    if accept_hits:
                        self._trace_event(
                            f"preroll hit accepted '{result}' (idle wake)"
                        )
                        return result
                    self._trace_preroll_discarded += 1
                    self._trace_event(
                        f"preroll candidate discarded '{result}' "
                        f"(buffered echo; live frames must confirm)"
                    )
            except Exception:
                break
        return None

    def _near_end_allowed(self, xiaoai) -> bool:
        """Diagnostic-only playback near-end ratio.

        A 0 dB floor here compares the cleaned near-end voice with the echo
        removed in the same 0.3 s slice.  With a healthy AEC the removed TTS
        echo is routinely louder than a user talking across the room, so real
        "你好小满" hits at 0.3/0.5/1.0 s after playback start were recognised
        by KWS and then silently rejected here (ratio -8.4/-7.3/-11.9 dB),
        while a quiet gap in the story raised the ratio and let the hit pass.
        Pure playback and playback containing the wake word both give zero
        KWS hits without this guard, so keep the ratio for diagnostics only
        and never discard a candidate that KWS accepted.
        """
        min_db = getattr(self, "near_end_min_db", None)
        ratio = None
        try:
            echo = getattr(xiaoai, "echo", None)
            if echo is not None:
                ratio = echo.near_end_ratio_db()
        except Exception:
            ratio = None
        self._last_near_end_ratio_db = None if ratio is None else float(ratio)
        if ratio is not None:
            logger.debug(
                f"[KWS] playback candidate near_end_ratio={float(ratio):.2f} dB "
                f"(configured floor={min_db}; advisory only, accepted)",
                module="KWS",
            )
        return True

    def _handle_result(self, result, xiaoai, playback_segment) -> bool:
        """Apply playback near-end guard, then dispatch a KWS hit once.

        Guard uses the speech-segment playback lock (not live echo_active), so
        a hit whose tail crosses echo_until is still checked consistently with
        the playback spotter that recognised it.
        """
        if not result:
            return False
        if self._is_remote_suppressed():
            self._trace_event(
                f"candidate '{result}' rejected by remote Wake Lease "
                f"({self.remote_suppress_reason})"
            )
            return False
        self._trace_kws_results += 1
        self._trace_event(
            f"candidate '{result}' seg={int(bool(playback_segment))} "
            f"vad={float(getattr(self, '_utt_max_vad', 0.0)):.3f}"
        )
        if playback_segment and not self._near_end_allowed(xiaoai):
            logger.debug(
                f"[KWS] playback candidate '{result}' rejected by "
                f"near_end_min_db={self.near_end_min_db}",
                module="KWS",
            )
            return False
        if self._is_remote_suppressed():
            self._trace_event(
                f"candidate '{result}' rejected before dispatch by remote Wake Lease"
            )
            return False
        if self._diag_on and self._diag_seg_started:
            self._diag_segment_end("HIT", text=result, playback=playback_segment)
        self._set_last_wakeup(result)
        logger.wakeup(result, module="KWS")
        self.on_message(result)
        self._wake_cooldown_until = time.monotonic() + 0.8
        self.vad_active = False
        self._segment_playback = False
        self.vad_silence_frames = 0
        self._preroll.clear()
        return True

    def _should_run_kws(self, state, barge_watch=None, barge_ready=None,
                        echo_active=True, remote_suppressed=None):
        """Gating decision for KWS (delegates to pure helpers for tests)."""
        if barge_watch is None:
            barge_watch = bool(getattr(self, "barge_watch", False))
        if remote_suppressed is None:
            remote_suppressed = self._is_remote_suppressed()
        return should_run_kws(
            paused=bool(self.paused),
            barge_watch=bool(barge_watch),
            barge_ready=bool(barge_ready),
            listening=state == DeviceState.LISTENING,
            speaking=state == DeviceState.SPEAKING,
            echo_active=bool(echo_active),
            remote_suppressed=bool(remote_suppressed),
        )

    def _detection_loop(self):
        SherpaOnnx.start()
        self._prewarm_playback_spotter()
        # Drop audio buffered while the two spotters were loading so KWS starts
        # from fresh microphone frames rather than replaying startup noise.
        self.stream.clear_input()
        self.stream.start_stream()
        while True:
            # 读取缓冲区音频数据
            frames = self.stream.read(self.frame_size)
            now = time.monotonic()
            if len(frames) != self.frame_size * 2:
                try:
                    self._diag_noframe_tick()
                except Exception:
                    pass
                if now >= self._watchdog_next_tick:
                    try:
                        self._watchdog_tick(now, self._idle_listen_condition())
                    except Exception as exc:
                        logger.warning(
                            f"[KWS-Watchdog] tick error: {type(exc).__name__}: {exc}",
                            module="KWS",
                        )
                time.sleep(0.01)
                continue
            self._last_valid_frame_ts = now

            # 在监听状态时暂停 KWS；播报(SPEAKING)期间按路线 A 保持运行，
            # 前提是回采在线、AEC 可消除回声（barge_in_ready）。
            xiaozhi = get_xiaozhi()
            state = xiaozhi.device_state if xiaozhi else None
            xiaoai = get_xiaoai()
            barge_ready = bool(xiaoai and xiaoai.barge_in_ready())
            barge_watch = bool(getattr(self, "barge_watch", False))
            if not frames:
                time.sleep(0.01)
                continue
            if time.monotonic() < self._wake_cooldown_until:
                time.sleep(0.01)
                continue
            # Playback active (loopback echo hangover window). In barge-watch
            # we only listen while sound is actually playing, so a pending TTS
            # request before playback starts cannot trigger a duplicate wake.
            echo_active = bool(
                xiaoai and getattr(xiaoai, "echo_until", -1) > GlobalStream.samples
            )
            gate = self._should_run_kws(
                state, barge_watch, barge_ready, echo_active
            )
            speech_prob = None
            is_speech = False
            if gate:
                # 先进行 VAD 检测。回声残留段（回采仍在有效期内）用更严格的
                # 门限，避免把播报残余判成人声。
                vad_threshold = self.echo_vad_threshold if echo_active else self.vad_threshold
                speech_prob = _SileroKw.vad(frames, self.sample_rate) or 0
                is_speech = speech_prob >= vad_threshold
            try:
                self._diag_frame_tick(
                    frames, gate, state, barge_watch, barge_ready,
                    echo_active, speech_prob,
                )
            except Exception:
                pass
            try:
                self._watchdog_tick(
                    now, bool(gate and not barge_watch and not echo_active)
                )
            except Exception as exc:
                logger.warning(
                    f"[KWS-Watchdog] tick error: {type(exc).__name__}: {exc}",
                    module="KWS",
                )
            self._maybe_trace(
                state, barge_watch, barge_ready, echo_active,
                speech_prob, is_speech, xiaoai, gate,
            )
            if not gate:
                if self._is_remote_suppressed():
                    # Another room owns the Wake Lease: drop any in-flight
                    # speech/barge state so no stale candidate can dispatch.
                    self.vad_active = False
                    self._segment_playback = False
                    self.vad_silence_frames = 0
                    self._barge_vad_win.clear()
                if barge_watch and not barge_ready:
                    # Reference dropped during playback: stop listening and
                    # revert to legacy behaviour immediately.
                    self.vad_active = False
                    self._segment_playback = False
                    self.vad_silence_frames = 0
                if (self._playback_roll_streams
                        or self._playback_roll_spotter is not None):
                    self._reset_playback_roll_spotter()
                self._preroll.clear()
                self._diag_seg_started = False
                time.sleep(0.01)
                continue

            if barge_watch and echo_active:
                # Barge-in path: feed every cleaned frame to the playback
                # spotter continuously. Do not wait for a VAD onset: early
                # near-end speech can be under-detected / detected only at its
                # tail by Silero, and VAD-gated pre-roll missed the leading
                # syllables while replaying buffered echo. A candidate is only
                # accepted when recent Silero output confirms near-end voice
                # (echo-only playback and TTS containing the wake word stay
                # rejected because their cleaned residual VAD stays near 0).
                self._capture_frame(frames)
                p = float(speech_prob or 0.0)
                self._barge_vad_win.append(p)
                recent_vad = max(self._barge_vad_win) if self._barge_vad_win else 0.0
                try:
                    _samples = (
                        np.frombuffer(frames, dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )
                    self._barge_energy.append(float(np.mean(_samples * _samples)))
                except Exception:
                    self._barge_energy.append(0.0)
                self._trace_kws_calls += 1
                try:
                    result = self._playback_roll_kws(frames)
                except Exception:
                    result = None
                if result:
                    if recent_vad >= 0.08:
                        self._utt_sq_sum = sum(self._barge_energy)
                        self._utt_frames = len(self._barge_energy)
                        self._utt_max_vad = recent_vad
                        self._trace_event(
                            f"cont_candidate '{result}' vad_max={recent_vad:.3f} "
                            f"vad={p:.3f} ewin={len(self._barge_energy)}"
                        )
                        self._handle_result(result, xiaoai, True)
                        self._reset_playback_roll_spotter()
                    else:
                        self._trace_event(
                            f"cont_candidate rejected '{result}' "
                            f"vad_max={recent_vad:.3f} vad={p:.3f}"
                        )
                continue

            if not (barge_watch and echo_active):
                if (self._playback_roll_streams
                        or self._playback_roll_spotter is not None):
                    self._reset_playback_roll_spotter()
            use_preroll = False
            prev_preroll = []
            idle_preroll = bool(not barge_watch and not echo_active)
            if not idle_preroll:
                self._preroll.clear()

            if is_speech:
                # 检测到语音，立即激活。流/阈值模式在语音段开始时锁定：
                # 播报中开始的“你好小满”即使尾音跨过 echo_until 进入空闲，
                # 仍继续用 playback stream，避免换流丢掉前半段识别状态。
                if not self.vad_active:
                    self.vad_active = True
                    self._segment_playback = bool(echo_active)
                    self.vad_start_time = time.time()
                    self._utt_sq_sum = 0.0
                    self._utt_frames = 0
                    self._utt_max_vad = 0.0
                    if idle_preroll and self._preroll:
                        prev_preroll = list(self._preroll)
                    self._preroll.clear()
                    if self._diag_on:
                        self._diag_seg_pre_frames = len(prev_preroll)
                        self._diag_seg_kws_start = self._trace_kws_calls
                        self._diag_seg_playback = bool(self._segment_playback)
                        self._diag_seg_started = True
                    if barge_watch or echo_active:
                        self._trace_event(
                            f"vad_onset vad={float(speech_prob or 0):.3f} "
                            f"echo={int(echo_active)} pre={len(prev_preroll)}"
                        )
                    logger.debug("检测到语音，开始 KWS 检测", module="KWS")

                self.vad_silence_frames = 0
                try:
                    _samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    self._utt_sq_sum += float(np.mean(_samples * _samples))
                    self._utt_frames += 1
                    self._utt_max_vad = max(self._utt_max_vad, float(speech_prob or 0.0))
                except Exception:
                    pass
                kws_threshold = (self.playback_kws_threshold
                                 if self._segment_playback else None)

                preroll_hit = None
                if prev_preroll:
                    # Normal idle path: feed pre-VAD audio including the
                    # leading "你好" that Silero onset may have delayed past.
                    # Echo/playback path never populates prev_preroll here
                    # (idle_preroll=False), preserving the old discard policy.
                    _t0 = time.monotonic()
                    preroll_hit = self._prime_kws_preroll(
                        prev_preroll, kws_threshold,
                        accept_hits=not self._segment_playback,
                    )
                    if barge_watch or echo_active:
                        self._trace_event(
                            f"preroll_done n={len(prev_preroll)} "
                            f"ms={(time.monotonic() - _t0) * 1000:.0f}"
                        )

                if preroll_hit:
                    self._handle_result(
                        preroll_hit, xiaoai, self._segment_playback
                    )
                else:
                    # 只在有语音时才进行 KWS 检测
                    self._trace_kws_calls += 1
                    result = (SherpaOnnx.kws(frames, threshold=kws_threshold)
                              if kws_threshold is not None else SherpaOnnx.kws(frames))
                    # 唤醒后重置状态（guard 在 _handle_result 内统一执行）
                    self._handle_result(result, xiaoai, self._segment_playback)
                    
            else:
                # 静音处理
                if self.vad_active:
                    self.vad_silence_frames += 1
                    
                    # 在激活状态下，允许一定的静音间隙
                    if self.vad_silence_frames <= self.vad_min_silence_frames:
                        # 继续将音频送入 KWS，允许短暂的静音；沿用本语音段
                        # 开始时锁定的 stream/threshold（见上）。
                        kws_threshold = (self.playback_kws_threshold
                                         if self._segment_playback else None)
                        self._trace_kws_calls += 1
                        result = (SherpaOnnx.kws(frames, threshold=kws_threshold)
                                  if kws_threshold is not None else SherpaOnnx.kws(frames))
                        self._handle_result(result, xiaoai, self._segment_playback)
                    else:
                        # 静音超过阈值，停止处理
                        self._segment_playback = False
                        duration_ms = self.vad_silence_frames * self.frame_duration_ms
                        active_duration_ms = (time.time() - self.vad_start_time) * 1000 if hasattr(self, 'vad_start_time') else -1
                        if self._diag_on and self._diag_seg_started:
                            self._diag_segment_end(
                                "MISS",
                                text="",
                                playback=self._diag_seg_playback,
                                extra=f"dur_ms={active_duration_ms:.0f}",
                            )
                        logger.debug(
                            (
                                f"检测到持续静音（{duration_ms:.0f}ms），暂停 KWS，"
                                f"本次 KWS 监听时长 {active_duration_ms:.0f}ms"
                            ),
                            module="KWS",
                        )
                        self.vad_active = False
                        self.vad_silence_frames = 0
                        self._preroll.clear()
                        self._diag_seg_started = False
                        # Reset Sherpa stream to discard partial recognition state,
                        # preventing leftover audio from the previous utterance
                        # from combining with the next one. Keep the prewarmed
                        # playback spotter cached: default reset() drops it and
                        # the next VAD onset rebuilds it for ~1 s right as the
                        # user starts "你好小满", causing a ~1 s KWS freeze and
                        # backlog (the exact early-barge failure).
                        SherpaOnnx.reset(preserve_extra=True)
                elif idle_preroll:
                    # Rolling ~768 ms pre-speech buffer for the next VAD onset.
                    self._preroll.append(frames)

    def _set_last_wakeup(self, result):
        frames = max(1, int(getattr(self, "_utt_frames", 0)))
        sq = max(getattr(self, "_utt_sq_sum", 0.0), 1e-12)
        rms_db = 10.0 * float(np.log10(sq / frames))
        self.last_wakeup = {
            "text": result,
            "rms_db": round(rms_db, 2),
            "vad_prob": round(float(getattr(self, "_utt_max_vad", 0.0)), 4),
            "frames": frames,
            "ts": time.time(),
        }
        logger.debug(f"[KWS] wake metrics: {self.last_wakeup}", module="KWS")

    def on_message(self, text: str):
        loop = get_app().loop if get_app() else get_xiaoai().async_loop
        logger.debug(f"[KWS] Dispatch wakeup event: {text}")
        future = asyncio.run_coroutine_threadsafe(
            EventManager.wakeup(text, "kws"),
            loop,
        )

        def _log_result(done_future):
            try:
                done_future.result()
            except Exception as exc:
                logger.error(f"[KWS] Wakeup dispatch failed: {type(exc).__name__}: {exc}")

        future.add_done_callback(_log_result)


KWS = _KWS()
