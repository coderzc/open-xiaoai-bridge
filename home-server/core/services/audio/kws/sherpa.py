import threading

import numpy as np
import sherpa_onnx

from core.utils.config import ConfigManager
from core.utils.file import get_model_file_path


class _SherpaOnnx:
    def __init__(self):
        # reset()/resume_for_barge() run on the asyncio loop thread while
        # kws() runs on the KWS detection thread; guard stream replacement and
        # decoding so a concurrent reset cannot pull the stream out from under
        # decode_stream().
        self._lock = threading.RLock()

    def _build(self, keywords_score, keywords_threshold):
        spotter = sherpa_onnx.KeywordSpotter(
            provider="cpu",
            num_threads=1,
            max_active_paths=8,
            keywords_score=keywords_score,
            keywords_threshold=keywords_threshold,
            num_trailing_blanks=0,
            keywords_file=get_model_file_path("keywords.txt"),
            tokens=get_model_file_path("tokens.txt"),
            encoder=get_model_file_path("encoder.onnx"),
            decoder=get_model_file_path("decoder.onnx"),
            joiner=get_model_file_path("joiner.onnx"),
        )
        return spotter, spotter.create_stream()

    def start(self):
        with self._lock:
            config = ConfigManager.instance()
            self.keywords_score = config.get_app_config("kws.keywords_score", 2.0)
            self.base_threshold = float(
                config.get_app_config("kws.keywords_threshold", 0.2)
            )
            self.keyword_spotter, self.stream = self._build(
                self.keywords_score, self.base_threshold
            )
            # Playback uses a separate threshold; build that spotter lazily so
            # non-barge deployments don't pay a second model load at startup.
            self._extra_spotters = {}

    def _extra(self, threshold):
        key = round(float(threshold), 4)
        if key not in self._extra_spotters:
            self._extra_spotters[key] = self._build(self.keywords_score, key)
        return self._extra_spotters[key]

    def reset(self, preserve_extra=False):
        """Reset streams to discard partial recognition state."""
        with self._lock:
            self.stream = self.keyword_spotter.create_stream()
            if preserve_extra:
                # Recreate streams only; keep loaded spotters cached.
                self._extra_spotters = {
                    key: (spotter, spotter.create_stream())
                    for key, (spotter, _stream) in getattr(self, "_extra_spotters", {}).items()
                }
            else:
                self._extra_spotters = {}

    def kws(self, frames, threshold=None):
        with self._lock:
            samples = np.frombuffer(frames, dtype=np.int16)
            samples = samples.astype(np.float32) / 32768.0
            if threshold is None or abs(float(threshold) - self.base_threshold) < 1e-6:
                spotter, stream = self.keyword_spotter, self.stream
            else:
                spotter, stream = self._extra(threshold)
            stream.accept_waveform(16000, samples)
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)
                result = spotter.get_result(stream)
                if result:
                    spotter.reset_stream(stream)
                    return result.lower()
            return None


SherpaOnnx = _SherpaOnnx()
