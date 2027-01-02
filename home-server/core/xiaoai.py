import asyncio
import json
import threading
import time

import numpy as np
import open_xiaoai_server

from core.ref import get_speaker, set_xiaoai
from core.services.audio.stream import GlobalStream
from core.services.audio.aec import SubbandEchoCanceller
from core.services.speaker import SpeakerManager
from core.wakeup_session import EventManager
from core.xiaoai_conversation import XiaoAIConversationController
from core.utils.base import json_decode
from core.utils.config import ConfigManager
from core.utils.logger import logger

ASCII_BANNER = """
▄▖      ▖▖▘    ▄▖▄▖
▌▌▛▌█▌▛▌▚▘▌▀▌▛▌▌▌▐ 
▙▌▙▌▙▖▌▌▌▌▌█▌▙▌▛▌▟▖
  ▌                
                                                                                                                
"""


class XiaoAI:
    speaker = SpeakerManager()
    async_loop: asyncio.AbstractEventLoop = None
    config_manager = ConfigManager.instance()
    conversation = XiaoAIConversationController()
    _input_gain_enabled = False
    _input_gain = 1.0
    _async_loop_ready = threading.Event()
    # Route-A barge-in echo canceller state.
    echo = None  # SubbandEchoCanceller, created on the first stereo frame
    echo_gain = 1.0
    _echo_seen = None
    # How many mic_ref packets were processed since reset.
    _echo_mic_ref_packets = 0
    # GlobalStream input up to this sample may still carry (cancelled) playback.
    echo_until = -1
    # AEC idle bypass state: AEC only runs while the reference is active (and
    # for a short tail after it stops); otherwise the mic is passed through
    # bit-exact via a delay line so idle gain is 0 dB.
    _aec_bypass = True
    _aec_silent_samples = 0
    _aec_packet_count = 0
    _mic_history = None
    _external_wakeup_keywords: set[str] = set()
    _suppressed_dialog_ids: set[str] = set()
    _suppressed_dialog_last_attempt: dict[str, float] = {}
    _MAX_SUPPRESSED_DIALOGS = 100
    _SUPPRESS_RETRY_INTERVAL = 0.35

    @classmethod
    def refresh_runtime_config(cls, *_args):
        """从配置中心同步运行时参数。"""
        cls.conversation.apply_runtime_config(
            cls.config_manager.get_app_config("xiaoai", {})
        )
        gain = cls.config_manager.get_app_config("audio_input.gain", 1.0)
        try:
            gain = float(gain)
        except (TypeError, ValueError):
            gain = 1.0
        cls._input_gain = max(1.0, min(gain, 8.0))
        cls._input_gain_enabled = cls._input_gain > 1.0
        echo_settings = cls.config_manager.get_app_config(
            "barge_in.echo_canceller", {}
        )
        try:
            cls.echo_gain = float(echo_settings.get("output_gain", 1.0))
        except (TypeError, ValueError):
            cls.echo_gain = 1.0
        wakeup_keywords = cls.config_manager.get_app_config("wakeup.keywords", [])
        cls._external_wakeup_keywords = {
            cls._normalize_text(keyword)
            for keyword in wakeup_keywords
            if isinstance(keyword, str) and cls._normalize_text(keyword)
        }

    @staticmethod
    def _normalize_text(text: str) -> str:
        if not isinstance(text, str):
            return ""
        return "".join(text.strip().lower().split())

    @staticmethod
    def _wake_lease_remote_active() -> bool:
        """True while another LX06 unit holds the active Wake Lease."""
        try:
            import sys as _sys
            mod = _sys.modules.get("lx06_wake_lease")
            if mod is not None:
                return bool(mod.is_remote_active_cached())
        except Exception:
            pass
        return False

    @classmethod
    def _is_external_wakeup_text(cls, text: str) -> bool:
        normalized = cls._normalize_text(text)
        return bool(normalized) and normalized in cls._external_wakeup_keywords

    @classmethod
    async def _suppress_dialog(cls, dialog_id: str, reason: str):
        if not dialog_id:
            return

        # Prevent unbounded growth: if too many stale dialog_ids accumulated
        # (missed Dialog.Finish events), clear them all before adding new one
        if len(cls._suppressed_dialog_ids) >= cls._MAX_SUPPRESSED_DIALOGS:
            logger.debug(
                f"[XiaoAI] Clearing {len(cls._suppressed_dialog_ids)} stale suppressed dialog_ids"
            )
            cls._suppressed_dialog_ids.clear()
            cls._suppressed_dialog_last_attempt.clear()

        is_new_dialog = dialog_id not in cls._suppressed_dialog_ids
        cls._suppressed_dialog_ids.add(dialog_id)

        if is_new_dialog:
            logger.info(
                f"[XiaoAI] 🛑 停止小爱当前对话: {reason}"
            )

        now = time.monotonic()
        last_attempt = cls._suppressed_dialog_last_attempt.get(dialog_id, 0.0)
        if not is_new_dialog and (now - last_attempt) < cls._SUPPRESS_RETRY_INTERVAL:
            return

        cls._suppressed_dialog_last_attempt[dialog_id] = now
        try:
            await cls.speaker.run_shell(
                "killall tts_play.sh miplayer 2>/dev/null; mphelper pause"
            )
            if is_new_dialog:
                await cls.speaker.wake_up(awake=False)
        except Exception as exc:
            logger.debug(
                f"[XiaoAI] Failed to pause suppressed dialog {dialog_id}: {exc}"
            )

    @classmethod
    def on_input_data(cls, data: bytes):
        """Legacy single-channel mic path (old clients, no loopback)."""
        audio_array = np.frombuffer(data, dtype=np.int16)
        if cls._input_gain_enabled and audio_array.size > 0:
            boosted = audio_array.astype(np.float32) * cls._input_gain
            audio_array = np.clip(boosted, -32768, 32767).astype(np.int16)
        GlobalStream.input(audio_array.tobytes())

    @classmethod
    def on_input_packet(cls, packet):
        """Route-A audio packet.

        ``packet`` is ``(data: bytes, metadata_json: str)`` forwarded by the
        native server. When metadata says ``layout == "mic_ref"`` the frame is
        stereo [mic, playback loopback]; echo is cancelled before the cleaned
        mono mic goes to VAD/KWS/ASR. Legacy clients arrive via
        ``on_input_data`` with no metadata.
        """
        data, metadata = cls._split_packet(packet)
        meta = {}
        if metadata:
            meta = json_decode(metadata) or {}
        if isinstance(meta, dict) and meta.get("layout") == "mic_ref":
            try:
                data = cls._cancel_echo(data)
            except Exception as exc:
                # A single malformed/stereo packet must not tear down the
                # native audio callback: log and pass the mic channel through.
                logger.error(
                    f"[AEC] mic_ref packet failed ({type(exc).__name__}: {exc}); "
                    "falling back to raw mic channel",
                    module="XiaoAI",
                )
                try:
                    if len(data) >= 4 and len(data) % 4 == 0:
                        frames = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
                        data = frames[:, 0].astype("<i2", copy=False).tobytes()
                    else:
                        data = b""
                except Exception:
                    data = b""
        try:
            cls.on_input_data(data)
        except Exception as exc:
            logger.error(
                f"[XiaoAI] invalid input packet dropped "
                f"({type(exc).__name__}: {exc})",
                module="XiaoAI",
            )

    @staticmethod
    def _split_packet(packet):
        """Accept (bytes, str) tuple/list, or bare bytes for forward compat."""
        if isinstance(packet, (tuple, list)) and len(packet) >= 1:
            data = packet[0]
            metadata = packet[1] if len(packet) > 1 else None
            return data, metadata
        return packet, None

    @classmethod
    def reset_barge_state(cls):
        """Reset route-A runtime state (used by tests and config reloads)."""
        cls.echo = None
        cls._echo_seen = None
        cls._echo_mic_ref_packets = 0
        cls.echo_until = -1
        cls._aec_bypass = True
        cls._aec_silent_samples = 0
        cls._aec_packet_count = 0
        cls._mic_history = None

    @classmethod
    def _cancel_echo(cls, data: bytes) -> bytes:
        """Route-A stereo [mic, playback] S16 in, cleaned mono S16 out.

        Echo cancellation is only applied while the playback loopback carries
        signal (plus a short tail after playback stops, to cancel the room
        reverberation already in the mic). When the reference is silent or
        stale the packet takes the idle bypass: the raw microphone is returned
        with exactly unity gain (through a fixed delay line matching the AEC's
        own latency), so a quiet room / post-playback mic is never attenuated.
        """
        if not data or len(data) < 4:
            return b""
        if len(data) % 4:
            # A mic_ref packet is stereo S16; a truncated/non-frame-aligned
            # payload cannot be split safely. Drop it instead of leaking raw
            # bytes downstream as mono PCM.
            return b""
        frames = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
        mic = frames[:, 0].astype(np.int16, copy=True)
        ref = frames[:, 1]
        n = len(mic)
        if n == 0:
            return b""

        cls._echo_seen = time.monotonic()
        cls._echo_mic_ref_packets = getattr(cls, "_echo_mic_ref_packets", 0) + 1
        barge = cls.config_manager.get_app_config("barge_in", {})
        canceller_cfg = cls.config_manager.get_app_config(
            "barge_in.echo_canceller", {}
        )
        release_ms = float(barge.get("echo_ref_release_ms", 150))
        silence_eps = int(barge.get("echo_ref_silence_eps", 4))
        release_samples = max(1, int(release_ms * 16))
        max_amp_db = float(barge.get("max_amplification_db", 0.0))
        max_amp = 10 ** (max_amp_db / 20.0)
        def _finish_cleaned(cleaned):
            """Clip to S16 and never let AEC amplify above the raw mic level.

            A transiently mis-converged filter must not raise echo/noise during
            playback (which would feed KWS a louder signal than without AEC).
            """
            out_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
            # Output is delayed by `delay`, so cap against the raw mic slice on
            # the same output timeline (delayed_mic), not the input packet.
            ref_rms = float(np.sqrt(np.mean(delayed_mic.astype(np.float64) ** 2)))
            cap = ref_rms * max_amp
            if out_rms > cap and out_rms > 1e-9:
                if cap <= 1e-9:
                    # Raw delayed mic is exact digital silence (e.g. abrupt
                    # playback stop): never let STFT/AEC ring-through exceed
                    # it. Without this branch the cap was skipped at 0.
                    cleaned = np.zeros_like(cleaned)
                else:
                    cleaned = cleaned * (cap / out_rms)
            return np.clip(np.round(cleaned), -32768, 32767).astype("<i2")

        if cls.echo is None:
            settings = canceller_cfg or {}
            cls.echo = SubbandEchoCanceller(
                sample_rate=16000,
                n_fft=int(settings.get("n_fft", 1024)),
                hop=int(settings.get("hop", 256)),
                taps=int(settings.get("taps", 8)),
                tau_s=float(settings.get("tau_s", 3.0)),
                solve_every=int(settings.get("solve_every", 4)),
                history_s=float(settings.get("history_s", 2.0)),
            )
            cls._aec_bypass = True
            cls._aec_silent_samples = 0
            cls._mic_history = np.zeros(cls.echo.delay, dtype=np.int16)

        delay = cls.echo.delay
        if cls._mic_history is None or len(cls._mic_history) != delay:
            cls._mic_history = np.zeros(delay, dtype=np.int16)

        # Delay line: exact microphone slice corresponding to the AEC's
        # intrinsic output latency, used in bypass and as the AEC prime.
        combined = np.concatenate([cls._mic_history, mic])
        delayed_mic = combined[:n]
        prev_history = cls._mic_history
        cls._mic_history = combined[n:]

        ref_peak = int(np.max(np.abs(ref.astype(np.int32)))) if n else 0
        ref_signal = ref_peak >= max(1, silence_eps)
        if ref_signal:
            cls._aec_silent_samples = 0
            if cls._aec_bypass:
                # Entering playback: reset streaming windows while keeping the
                # learned filter, then prime with the last `delay` raw mic
                # samples so output is phase-continuous (no startup dropout).
                cls.echo.reset_stream()
                if len(prev_history):
                    cls.echo.process(
                        prev_history.astype(np.float64),
                        np.zeros(delay, dtype=np.float64),
                    )
                cls._aec_bypass = False
                logger.debug(
                    "[AEC] playback detected — active echo cancellation",
                    module="XiaoAI",
                )
            cleaned = cls.echo.process(
                mic.astype(np.float64), ref.astype(np.float64)
            ) * cls.echo_gain
            out = _finish_cleaned(cleaned)
            hangover_ms = int(barge.get("echo_vad_hangover_ms", 300))
            cls.echo_until = (
                getattr(GlobalStream, "samples", 0)
                + n
                + delay
                + hangover_ms * 16
            )
        elif cls._aec_bypass:
            # Idle / no loopback signal: exact unity-gain mic passthrough.
            out = delayed_mic
        else:
            cls._aec_silent_samples += n
            if cls._aec_silent_samples >= release_samples:
                # Playback tail elapsed: drop the stream windows and switch to
                # the unity-gain delay line immediately.
                cls.echo.reset_stream()
                cls._aec_bypass = True
                cls._aec_silent_samples = 0
                out = delayed_mic
                logger.debug(
                    f"[AEC] reference silent >= {release_ms:.0f} ms — "
                    "idle bypass active (gain 0.0 dB)",
                    module="XiaoAI",
                )
            else:
                cleaned = cls.echo.process(
                    mic.astype(np.float64), ref.astype(np.float64)
                ) * cls.echo_gain
                out = _finish_cleaned(cleaned)

        cls._aec_packet_count += 1
        if not cls._aec_bypass and (cls._aec_packet_count % 25 == 0):
            reduction = cls.echo.reduction_db()
            if reduction is not None:
                logger.debug(
                    f"[AEC] ref_active={cls.echo.ref_active} "
                    f"reduction={reduction:.1f} dB",
                    module="XiaoAI",
                )
        return out.astype("<i2", copy=False).tobytes()

    @classmethod
    def echo_reference_live(cls) -> bool:
        """True while the client is still forwarding the playback loopback."""
        seen = cls._echo_seen
        if seen is None:
            return False
        stale_s = float(
            cls.config_manager.get_app_config("barge_in.stale_s", 2.0)
        )
        now = time.monotonic()
        if now - seen >= stale_s:
            return False
        # Liveness here means the client is still forwarding mic_ref packets.
        # Do NOT require recent non-silent loopback: an idle room legitimately
        # has a silent reference, and treating that as "dead" would make the
        # external controller fall back to the legacy stop-recording path
        # before the very first TTS. A truly silent/dead ref is still safe:
        # echo_until/echo_active only arms after a non-silent ref packet, so
        # barge KWS never listens on raw playback echo and AEC stays bypassed.
        return True

    @classmethod
    def barge_in_ready(cls) -> bool:
        """Whether playback-time listening is allowed: master switch on and a
        live loopback stream to cancel echo against."""
        if not cls.config_manager.get_app_config("barge_in.enabled", True):
            return False
        if not cls.config_manager.get_app_config("barge_in.echo_reference", True):
            return False
        return cls.echo_reference_live()

    @classmethod
    def on_output_data(cls, data: bytes):
        async def on_output_data_async(data: bytes):
            return await open_xiaoai_server.on_output_data(data)

        asyncio.run_coroutine_threadsafe(
            on_output_data_async(data),
            cls.async_loop,
        )

    @classmethod
    async def run_shell(cls, script: str, timeout: float = 10 * 1000):
        return await open_xiaoai_server.run_shell(script, timeout)

    @classmethod
    async def on_event(cls, event: str):
        event_json = json_decode(event) or {}
        if not isinstance(event_json, dict):
            logger.debug("[XiaoAI] 忽略非字典事件负载")
            return

        event_data = event_json.get("data", {})
        event_type = event_json.get("event")

        if not event_json.get("event"):
            return

        # 记录所有事件用于调试监听退出
        logger.debug(f"[XiaoAI] 📡 收到事件: {event_type} | 数据: {event_data}")

        if event_type == "instruction":
            if not isinstance(event_data, dict):
                logger.debug(
                    f"[XiaoAI] 忽略非字典 instruction 数据: {event_data}"
                )
                return

            raw_line = event_data.get("NewLine")
            if not raw_line:
                return

            line = json_decode(raw_line) if isinstance(raw_line, str) else raw_line
            if not isinstance(line, dict):
                logger.debug(f"[XiaoAI] 忽略无法解析的指令行: {raw_line}")
                return

            header = line.get("header", {}) if isinstance(line.get("header"), dict) else {}
            dialog_id = header.get("dialog_id", "")
            namespace = header.get("namespace")
            header_name = header.get("name")

            if dialog_id and dialog_id in cls._suppressed_dialog_ids:
                if namespace in {"Nlp", "SpeechSynthesizer", "AudioPlayer"}:
                    await cls._suppress_dialog(
                        dialog_id,
                        f"{namespace}.{header_name}",
                    )
                    return
                if namespace == "Dialog" and header_name == "Finish":
                    cls._suppressed_dialog_ids.discard(dialog_id)
                    cls._suppressed_dialog_last_attempt.pop(dialog_id, None)
                    logger.debug(
                        f"[XiaoAI] Cleared suppressed dialog: {dialog_id}"
                    )
                    return

            if (
                line
                and isinstance(line.get("header"), dict)
                and namespace == "SpeechRecognizer"
            ):
                if header_name == "RecognizeResult":
                    payload = line.get("payload", {})
                    if not isinstance(payload, dict):
                        logger.debug(
                            f"[XiaoAI] 忽略非字典 RecognizeResult payload: {payload}"
                        )
                        return

                    results = payload.get("results") or []
                    first_result = results[0] if results else {}
                    if isinstance(first_result, dict):
                        text = first_result.get("text") or ""
                    elif isinstance(first_result, str):
                        text = first_result
                    else:
                        text = ""
                    is_final = payload.get("is_final")
                    is_vad_begin = payload.get("is_vad_begin")

                    if EventManager.consume_xiaoai_asr_result(
                        dialog_id=dialog_id,
                        text=text,
                        is_final=is_final,
                        is_vad_begin=is_vad_begin,
                    ):
                        if dialog_id and text and is_final:
                            await cls._suppress_dialog(
                                dialog_id,
                                f"Bridge 接管原生 ASR",
                            )
                        return
                    
                    # 只有明确的 is_vad_begin=False 且没有文本时才触发唤醒
                    # 避免重复触发
                    if not text and is_vad_begin is False:
                        if cls._wake_lease_remote_active():
                            logger.info(
                                "[WakeLease] suppress native XiaoAI wake (remote room active)",
                                module="XiaoAI",
                            )
                            if dialog_id:
                                await cls._suppress_dialog(dialog_id, "remote Wake Lease")
                            return
                        logger.wakeup("小爱同学", module="XiaoAI")
                        cls.conversation.reset_retries()
                        EventManager.on_interrupt()
                    elif text and is_final and cls._is_external_wakeup_text(text):
                        await cls._suppress_dialog(
                            dialog_id,
                            f"外部唤醒词接管: {text}",
                        )
                        if cls._wake_lease_remote_active():
                            logger.info(
                                "[WakeLease] suppress native ASR external-wake (remote room active)",
                                module="XiaoAI",
                            )
                            return
                        await EventManager.wakeup(text, "kws")
                        return
                    elif text and is_final:
                        if cls._wake_lease_remote_active():
                            logger.info(
                                f"[WakeLease] suppress native XiaoAI command while remote active: {text!r}",
                                module="XiaoAI",
                            )
                            if dialog_id:
                                await cls._suppress_dialog(dialog_id, "remote Wake Lease")
                            return
                        logger.info(f"[XiaoAI] 🔥 收到指令: {text}")
                        cls.conversation.reset_retries()
                        await cls.conversation.handle_text_command(
                            text,
                            get_speaker(),
                        )
                        await EventManager.wakeup(text, "xiaoai")
                    elif is_final and not text:
                        logger.debug("[XiaoAI] 🛑 小爱监听超时自动退出")
                        await cls.conversation.handle_listening_timeout(
                            get_speaker()
                        )
            elif (
                line
                and isinstance(line.get("header"), dict)
                and namespace == "AudioPlayer"
            ):
                cls.conversation.handle_audio_player_instruction(header_name)
        elif event_type == "playing":
            if not isinstance(event_data, str):
                logger.debug(
                    f"[XiaoAI] 忽略非字符串 playing 数据: {event_data}"
                )
                return

            playing_status = event_data.lower()
            
            get_speaker().status = playing_status
            await cls.conversation.handle_playing_status(
                playing_status,
                get_speaker(),
            )
        
        else:
            # 记录未处理的事件类型，可能包含监听退出信息
            logger.debug(f"[XiaoAI] ❓ 未处理的事件类型: {event_type} | 完整数据: {event_json}")

    @classmethod
    def __init_background_event_loop(cls):
        def run_event_loop():
            cls.async_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(cls.async_loop)
            cls._async_loop_ready.set()
            cls.async_loop.run_forever()

        thread = threading.Thread(target=run_event_loop, daemon=True)
        thread.start()
        cls._async_loop_ready.wait(timeout=2)

    @classmethod
    def __on_event(cls, event: str):
        future = asyncio.run_coroutine_threadsafe(
            cls.on_event(event),
            cls.async_loop,
        )

        def _log_result(done_future):
            try:
                done_future.result()
            except Exception as exc:
                logger.error(
                    f"[XiaoAI] Event handler failed: {type(exc).__name__}: {exc}"
                )

        future.add_done_callback(_log_result)

    @classmethod
    async def init_xiaoai(cls):
        cls.refresh_runtime_config()
        cls.config_manager.add_reload_listener(cls.refresh_runtime_config)
        set_xiaoai(XiaoAI)
        GlobalStream.on_output_data = cls.on_output_data
        open_xiaoai_server.register_fn("on_input_data", cls.on_input_data)
        open_xiaoai_server.register_fn("on_input_packet", cls.on_input_packet)
        open_xiaoai_server.register_fn("on_event", cls.__on_event)
        cls._apply_echo_ref_config()
        cls.__init_background_event_loop()
        logger.info("[XiaoAI] 启动小爱音箱服务...")
        print(ASCII_BANNER)
        await open_xiaoai_server.start_server()

    @classmethod
    def _apply_echo_ref_config(cls):
        """Ask the native server to include the loopback capture in every
        recording request. No-op when barge-in/echo_reference is disabled or
        the running native build predates ``set_echo_ref``."""
        if not cls.config_manager.get_app_config("barge_in.enabled", True):
            return
        if not cls.config_manager.get_app_config("barge_in.echo_reference", True):
            return
        if not hasattr(open_xiaoai_server, "set_echo_ref"):
            logger.warning(
                "[XiaoAI] 原生服务端缺少 set_echo_ref，回采未启用（旧 native 构建）"
            )
            return
        capture = cls.config_manager.get_app_config("barge_in.capture", {})
        try:
            open_xiaoai_server.set_echo_ref(json.dumps(capture))
            logger.info(f"[XiaoAI] 回采已启用: {capture}")
        except Exception as exc:
            logger.error(f"[XiaoAI] set_echo_ref 失败: {exc}")

    @classmethod
    def stop_conversation(cls):
        cls.conversation.stop()
