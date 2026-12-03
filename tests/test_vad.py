import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.services.audio.stream import GlobalStream


class VADTest(unittest.TestCase):
    def setUp(self):
        config = mock.Mock()
        config.get_app_config.return_value = {}
        self.events = mock.Mock()
        self.model = mock.Mock()
        spec = importlib.util.spec_from_file_location(
            "vad_for_test", ROOT / "core/services/audio/vad/__init__.py"
        )
        self.module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules,
            {
                "core.services.audio.vad.silero": SimpleNamespace(Silero=self.model),
                "core.utils.config": SimpleNamespace(
                    ConfigManager=SimpleNamespace(instance=lambda: config)
                ),
                "core.wakeup_session": SimpleNamespace(EventManager=self.events),
            },
        ), mock.patch("core.ref.set_vad"):
            spec.loader.exec_module(self.module)

        self.vad = self.module.VAD
        with mock.patch.object(self.module.threading, "Thread"):
            self.vad.start()
        self.addCleanup(self.vad.pause)
        self.speech = b"\x01\x00" * self.vad.frame_size
        self.silence = bytes(len(self.speech))

    def test_start_waits_for_a_session_without_buffering_audio(self):
        self.assertTrue(self.vad.paused)
        self.assertIsNone(self.vad.target)
        self.assertFalse(self.vad.stream.is_active())
        GlobalStream.input(self.speech)
        self.assertFalse(self.vad.stream.input_bytes)
        self.vad._handle_speech_frame(self.speech)
        self.assertFalse(self.vad.speech_frames)
        self.events.on_speech.assert_not_called()

    def test_silence_detection_does_not_keep_speech_frames(self):
        self.vad.resume("silence")
        for _ in range(15):
            self.vad._handle_silence_frame(self.silence)
        self.vad._handle_speech_frame(self.speech)
        self.assertEqual(self.vad.silence_count, 0)
        self.assertFalse(self.vad.speech_frames)
        self.events.on_speech.assert_not_called()
        self.events.on_silence.assert_not_called()

        for _ in range(16):
            self.vad._handle_silence_frame(self.silence)
        self.events.on_silence.assert_called_once_with()
        self.assertTrue(self.vad.paused)
        self.assertIsNone(self.vad.target)
        self.assertFalse(self.vad.stream.is_active())

    def test_speech_is_converted_once_at_detection(self):
        self.vad.resume("speech")
        self.vad._handle_silence_frame(self.silence)
        with mock.patch.object(self.module, "bytes", wraps=bytes, create=True) as convert:
            for _ in range(7):
                self.vad._handle_speech_frame(self.speech)
            self.events.on_speech.assert_not_called()
            convert.assert_not_called()

            self.vad._handle_speech_frame(self.speech)
            convert.assert_called_once()
        self.events.on_speech.assert_called_once_with(self.silence + self.speech * 8)
        self.assertTrue(self.vad.paused)
        self.assertFalse(self.vad.speech_frames)

    def test_resume_discards_a_frame_from_the_previous_session(self):
        self.vad.resume("speech")
        GlobalStream.input(self.speech)

        def restart_during_inference(*_args):
            self.vad.pause()
            self.vad.resume("speech")
            return 1.0

        self.model.vad.side_effect = restart_during_inference
        with mock.patch.object(self.module.time, "sleep", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                self.vad._detection_loop()

        self.model.vad.assert_called_once_with(self.speech, self.vad.sample_rate)
        self.assertFalse(self.vad.speech_frames)
        self.assertEqual(self.vad.speech_count, 0)


if __name__ == "__main__":
    unittest.main()
