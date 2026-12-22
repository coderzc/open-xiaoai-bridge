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

        # 状态变量
        self.paused = True
        self.thread = None
        self._state_lock = threading.RLock()
        self._generation = 0
        self.target = None  # 检测目标 speech/silence
        self._reset_state()

        self.audio = None
        self.stream = None

        self.apply_runtime_config()
        self.config_manager.add_reload_listener(self._on_config_reload)

    def apply_runtime_config(self):
        """同步最新 VAD 配置。"""
        config = self.config_manager.get_app_config("vad", {})
        self.threshold = config.get("threshold", 0.01)
        self.min_speech_duration = config.get("min_speech_duration", 250)
        self.min_silence_duration = config.get("min_silence_duration", 500)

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
        self.speech_frames = bytearray()
        self.silence_frames = bytearray()

    def start(self):
        """启动VAD检测器"""
        logger.vad_event("语音活动检测服务启动", f"最小语音时长={self.min_speech_duration}ms, 最小静音时长={self.min_silence_duration}ms, 阈值={self.threshold}")
        
        self._initialize_audio_stream()

        # 等待会话恢复检测后再读取音频。
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()

    def pause(self, *, owner=None):
        """暂停VAD检测"""
        with self._state_lock:
            if owner is not None and owner is not self._owner:
                return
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
            self._reset_state()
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
        self.silence_count = 0
        if self.target != "speech":
            return

        # 每个 int16 样本占两个字节，时长阈值按样本数比较。
        self.speech_count += len(frames) // 2
        if not self.speech_frames:
            self.speech_frames.extend(self.silence_frames)
        self.speech_frames.extend(frames)

        if self.speech_count > self.min_speech_duration * self.sample_rate / 1000:
            speech_bytes = bytes(self.speech_frames)
            callback = self._on_speech or EventManager.on_speech
            self.pause()
            callback(speech_bytes)

    def _handle_silence_frame(self, frames):
        """处理静音帧"""
        # Count in samples, not bytes (int16 => 2 bytes/sample), to match the
        # min_silence_duration * rate / 1000 threshold below.
        self.silence_count += len(frames) // 2
        self.speech_count = 0

        if self.target == "speech":
            if not self.speech_frames:
                # 如果之前没有语音片段，则将当前帧加入静音片段
                self.silence_frames.extend(frames)
                # 确保静音片段长度不超过 1s
                self.silence_frames = self.silence_frames[
                    -1 * 1 * 2 * self.sample_rate :
                ]
            else:
                # 如果之前有语音片段，则将当前帧加入语音片段
                self.speech_frames.extend(frames)

        if (
            self.target == "silence"
            and self.silence_count > self.min_silence_duration * self.sample_rate / 1000
        ):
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
