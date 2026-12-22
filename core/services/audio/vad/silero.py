import numpy as np
import onnxruntime as ort

from core.utils.file import get_model_file_path
from core.utils.logger import logger


def _load_session():
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        get_model_file_path("silero_vad.onnx"),
        providers=["CPUExecutionProvider"],
        sess_options=opts,
    )


class OnnxWrapper:
    def __init__(self, session):
        self.session = session
        self.reset_states()
        self.sample_rates = [8000, 16000]

    def _validate_input(self, x, sr: int):
        if len(x.shape) == 1:
            x = np.expand_dims(x, 0)
        if len(x.shape) > 2:
            raise ValueError(
                f"Too many dimensions for input audio chunk {len(x.shape)}"
            )

        if sr != 16000 and (sr % 16000 == 0):
            step = sr // 16000
            x = x[:, ::step]
            sr = 16000

        if sr not in self.sample_rates:
            raise ValueError(
                f"Supported sampling rates: {self.sample_rates} (or multiply of 16000)"
            )
        if sr / x.shape[1] > 31.25:
            raise ValueError("Input audio chunk is too short")

        return x, sr

    def reset_states(self, batch_size=1):
        self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
        self._context = np.zeros(0, dtype=np.float32)
        self._last_sr = 0
        self._last_batch_size = 0

    def __call__(self, x, sr: int):
        x, sr = self._validate_input(x, sr)
        num_samples = 512 if sr == 16000 else 256

        if x.shape[-1] != num_samples:
            raise ValueError(
                f"Provided number of samples is {x.shape[-1]} (Supported values: 256 for 8000 sample rate, 512 for 16000)"
            )

        batch_size = x.shape[0]
        context_size = 64 if sr == 16000 else 32

        if not self._last_batch_size:
            self.reset_states(batch_size)
        if (self._last_sr) and (self._last_sr != sr):
            self.reset_states(batch_size)
        if (self._last_batch_size) and (self._last_batch_size != batch_size):
            self.reset_states(batch_size)

        if not len(self._context):
            self._context = np.zeros((batch_size, context_size), dtype=np.float32)

        x = np.concatenate([self._context, x], axis=1)
        if sr in [8000, 16000]:
            ort_inputs = {
                "input": x,
                "state": self._state,
                "sr": np.array(sr, dtype="int64"),
            }
            ort_outs = self.session.run(None, ort_inputs)
            out, state = ort_outs
            self._state = state
        else:
            raise ValueError()

        self._context = x[..., -context_size:]
        self._last_sr = sr
        self._last_batch_size = batch_size
        return out


class _Silero:
    def __init__(self, session) -> None:
        self.model = OnnxWrapper(session)

    def vad(self, frames, sample_rate):
        try:
            audio_int16 = np.frombuffer(frames, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0
            return self.model(audio_float32, sample_rate).item()
        except Exception as e:
            import traceback
            logger.error(f"{str(e)}", module="SileroVAD")
            logger.error(
                f"frames length: {len(frames) if frames else 'None'}",
                module="SileroVAD",
            )
            logger.error(f"sample_rate: {sample_rate}", module="SileroVAD")
            logger.debug(traceback.format_exc(), module="SileroVAD")
            return None


def create_silero() -> _Silero:
    """创建一个独立的 Silero 实例。

    OnnxWrapper 内部持有时序状态（``_state`` / ``_context``），是流式推理的
    跨帧缓存。多条音频流交替调用同一个实例时，状态会互相污染，概率输出不再
    可信。因此需要与 ``Silero`` 并行运行的场景（例如 KWS 与 VAD 同时工作）
    必须各自持有一个独立实例。
    """
    return _Silero(_session)


# Only the inference session is shared. Each stream owns its recurrent state.
_session = _load_session()
Silero = create_silero()
