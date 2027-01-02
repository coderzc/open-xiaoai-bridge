import threading
import time

from core.ref import set_vad
from core.services.audio.stream import MyAudio
from core.services.audio.vad.silero import Silero
from core.services.protocols.typing import AudioConfig
from core.utils.config import ConfigManager
from core.utils.logger import logger
from core.wakeup_session import EventManager


class _VAD:
    def __init__(self):
        set_vad(self)
        self.config_manager = ConfigManager.instance()

        # 参数设置
        self.sample_rate = 16000
        self.frame_size = 512
        self.threshold = 0.01
        self.min_speech_duration = 250
        self.min_silence_duration = 500
        self.silence_tiers = [(0.0, 500.0)]

        # 状态变量
        self.paused = True
        self.thread = None
        self._state_lock = threading.RLock()
        self._generation = 0
        self.target = None  # 检测目标 speech/silence
        self._pending_utterance_speech_samples = 0
        self._reset_state()

        self.audio = None
        self.stream = None

        self.apply_runtime_config()
        self.config_manager.add_reload_listener(self._on_config_reload)

    @staticmethod
    def _parse_silence_tiers(raw):
        """解析静音判停分档配置：[[累计语音ms, 静音判停ms], ...]。"""
        tiers = []
        if isinstance(raw, (list, tuple)):
            for item in raw:
                try:
                    if isinstance(item, dict):
                        speech_ms = float(item.get("speech_ms", item.get("speech", 0)))
                        silence_ms = float(item.get("silence_ms", item.get("silence", 0)))
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        speech_ms = float(item[0])
                        silence_ms = float(item[1])
                    else:
                        continue
                except (TypeError, ValueError):
                    continue
                if speech_ms < 0 or silence_ms <= 0:
                    continue
                tiers.append((speech_ms, silence_ms))
        tiers.sort(key=lambda x: x[0])
        dedup = []
        for speech_ms, silence_ms in tiers:
            if dedup and speech_ms == dedup[-1][0]:
                dedup[-1] = (speech_ms, silence_ms)
            else:
                dedup.append((speech_ms, silence_ms))
        return dedup

    def apply_runtime_config(self):
        """同步最新 VAD 配置。"""
        config = self.config_manager.get_app_config("vad", {})
        self.threshold = config.get("threshold", 0.01)
        self.min_speech_duration = config.get("min_speech_duration", 250)
        self.min_silence_duration = config.get("min_silence_duration", 500)
        base_ms = float(self.min_silence_duration)

        tiers = self._parse_silence_tiers(config.get("silence_tiers"))
        if not tiers:
            # 兼容旧的两档配置键（当前线上 config 已改为 silence_tiers）。
            try:
                long_speech = float(config.get("long_speech_duration", 0) or 0)
                long_silence = float(config.get("long_silence_duration", base_ms) or base_ms)
            except (TypeError, ValueError):
                long_speech, long_silence = 0.0, base_ms
            tiers = [(0.0, base_ms)]
            if long_speech > 0 and long_silence > base_ms:
                tiers.append((long_speech, long_silence))
        if not tiers or tiers[0][0] > 0:
            tiers.insert(0, (0.0, base_ms))
        self.silence_tiers = tiers
        if self._active_tier_index >= len(tiers):
            self._active_tier_index = 0
            self._adaptive_threshold_active = False

    def _on_config_reload(self, *_args):
        """配置重载后刷新运行时参数。"""
        self.apply_runtime_config()

    def _reset_state(self):
        """重置状态"""
        self._generation += 1
        self._owner = None
        self._on_speech = None
        self._on_silence = None
        self._on_frame = None
        self.speech_count = 0
        self.silence_count = 0
        self.utterance_speech_samples = 0
        self._active_tier_index = 0
        self._adaptive_threshold_active = False
        self.speech_frames = bytearray()
        self.silence_frames = bytearray()

    def _tier_range_label(self, index):
        """生成档位对应的累计语音时长范围（便于日志显示）。"""
        tiers = self.silence_tiers
        start = float(tiers[index][0])
        if index + 1 < len(tiers):
            end = float(tiers[index + 1][0])
            if start <= 0:
                return f"<{end / 1000.0:.1f}s"
            return f"{start / 1000.0:.1f}s-{end / 1000.0:.1f}s"
        return f">={start / 1000.0:.1f}s"

    def _tier_desc(self, index):
        if not self.silence_tiers:
            return "第1/1档"
        index = max(0, min(index, len(self.silence_tiers) - 1))
        return f"第{index + 1}/{len(self.silence_tiers)}档({self._tier_range_label(index)})"

    def _effective_silence_duration_ms(self):
        """返回本轮静音判停阈值，按本轮累计语音时长逐档放宽。"""
        tiers = self.silence_tiers
        if not tiers:
            return float(self.min_silence_duration)

        speech_ms = self.utterance_speech_samples * 1000.0 / self.sample_rate
        index = 0
        for i, (start_ms, _silence_ms) in enumerate(tiers):
            if speech_ms >= start_ms:
                index = i
            else:
                break

        old_index = self._active_tier_index
        if old_index >= len(tiers):
            old_index = 0
        old_ms = float(tiers[old_index][1])
        new_ms = float(tiers[index][1])
        self._active_tier_index = index
        self._adaptive_threshold_active = index != 0
        if index != old_index:
            logger.vad_event(
                "静音判停切换长句阈值",
                f"{self._tier_desc(old_index)} {old_ms:.0f}ms -> "
                f"{self._tier_desc(index)} {new_ms:.0f}ms, "
                f"本轮累计语音={speech_ms:.0f}ms",
            )
        return new_ms

    def start(self):
        """启动VAD检测器"""
        tiers = self.silence_tiers
        base_ms = float(tiers[0][1]) if tiers else float(self.min_silence_duration)
        if len(tiers) > 1:
            parts = []
            for i, (_start_ms, silence_ms) in enumerate(tiers):
                parts.append(f"{self._tier_range_label(i)}:{silence_ms / 1000.0:.1f}s")
            adaptive_desc = "分档[" + ", ".join(parts) + "]"
        else:
            adaptive_desc = "关闭"
        logger.vad_event(
            "语音活动检测服务启动",
            f"最小语音时长={self.min_speech_duration}ms, "
            f"基础静音时长={base_ms:.0f}ms, "
            f"长句自适应={adaptive_desc}, 阈值={self.threshold}",
        )

        self._initialize_audio_stream()

        # 等待会话恢复检测后再读取音频。
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()

    def pause(self, *, owner=None):
        """暂停VAD检测"""
        with self._state_lock:
            if owner is not None and owner is not self._owner:
                return
            if self._adaptive_threshold_active or self._active_tier_index > 0:
                tiers = self.silence_tiers
                cur_index = self._active_tier_index
                if cur_index >= len(tiers):
                    cur_index = 0
                cur_ms = float(tiers[cur_index][1]) if tiers else float(self.min_silence_duration)
                base_ms = float(tiers[0][1]) if tiers else float(self.min_silence_duration)
                speech_ms = self.utterance_speech_samples * 1000.0 / self.sample_rate
                logger.vad_event(
                    "静音判停恢复基础值",
                    f"{self._tier_desc(cur_index)} {cur_ms:.0f}ms -> "
                    f"{self._tier_desc(0)} {base_ms:.0f}ms, "
                    f"本轮累计语音={speech_ms:.0f}ms",
                )
            self.paused = True
            self.target = None
            self._reset_state()
            if self.stream is not None:
                self.stream.stop_stream()

    def resume(
        self, target: str, *, owner=None, on_speech=None, on_silence=None, on_frame=None
    ):
        """恢复VAD检测"""
        with self._state_lock:
            pending_speech = 0
            if target == "silence":
                pending_speech = self._pending_utterance_speech_samples
            self._pending_utterance_speech_samples = 0
            self._reset_state()
            self.utterance_speech_samples = pending_speech
            self.stream.clear_input()
            self.stream.start_stream()
            self._owner = owner
            self._on_speech = on_speech
            self._on_silence = on_silence
            self._on_frame = on_frame
            self.target = target
            self.paused = False

    def _handle_speech_frame(self, frames):
        """处理语音帧"""
        samples = len(frames) // 2
        self.silence_count = 0

        if self.target == "silence":
            # 正常录音阶段：累计本轮所有语音帧，供分档静音判停使用。
            self.utterance_speech_samples += samples
            self._effective_silence_duration_ms()
            return

        if self.target != "speech":
            return

        # 每个 int16 样本占两个字节，时长阈值按样本数比较。
        self.speech_count += samples
        self.utterance_speech_samples += samples
        if not self.speech_frames:
            self.speech_frames.extend(self.silence_frames)
        self.speech_frames.extend(frames)

        if self.speech_count > self.min_speech_duration * self.sample_rate / 1000:
            speech_bytes = bytes(self.speech_frames)
            callback = self._on_speech or EventManager.on_speech
            # 将确认开口的语音计入本轮累计时长，切换 silence 目标后继续累加。
            self._pending_utterance_speech_samples = self.utterance_speech_samples
            self.pause()
            callback(speech_bytes)

    def _handle_silence_frame(self, frames):
        """处理静音帧"""
        # Count in samples, not bytes (int16 => 2 bytes/sample), to match the
        # per-tier silence_duration * rate / 1000 threshold below.
        self.silence_count += len(frames) // 2
        self.speech_count = 0

        if self.target == "speech":
            self.utterance_speech_samples = 0
            if self.speech_frames:
                # A rejected candidate already contains the preceding pre-roll.
                self.silence_frames = self.speech_frames
                self.speech_frames = bytearray()
            self.silence_frames.extend(frames)
            # Keep at most one second of mono int16 audio.
            del self.silence_frames[: -2 * self.sample_rate]

        if self.target == "silence":
            effective_silence_ms = self._effective_silence_duration_ms()
            if self.silence_count > effective_silence_ms * self.sample_rate / 1000:
                callback = self._on_silence or EventManager.on_silence
                self.pause()
                callback()

    def _initialize_audio_stream(self):
        """初始化独立的音频流"""
        try:
            # 创建 PyAudio 实例
            self.audio = MyAudio.create()
            # 创建输入流
            self.stream = self.audio.open(
                format=AudioConfig.FORMAT,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.frame_size,
                start=False,
            )
            return True
        except Exception:
            return False

    def _close_audio_stream(self):
        """关闭音频流"""
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
                self.stream = None

            if self.audio:
                self.audio.terminate()
                self.audio = None

        except Exception:
            pass

    def _detection_loop(self):
        """VAD检测主循环"""
        while True:
            with self._state_lock:
                stream = None if self.paused else self.stream
                if stream is not None:
                    generation = self._generation
                    frames = stream.read(self.frame_size)

            if stream is None:
                time.sleep(0.1)
                continue
            if len(frames) != self.frame_size * 2:
                time.sleep(0.01)
                continue

            # 检测是否是语音
            speech_prob = Silero.vad(frames, self.sample_rate) or 0
            is_speech = speech_prob >= self.threshold
            with self._state_lock:
                # 推理期间会话可能已经暂停或切换，丢弃上一轮的结果。
                if generation == self._generation:
                    if self._on_frame is not None:
                        self._on_frame(frames)
                    if is_speech:
                        self._handle_speech_frame(frames)
                    else:
                        self._handle_silence_frame(frames)

            time.sleep(0.01)


VAD = _VAD()
