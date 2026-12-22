import asyncio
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


class VADTest(unittest.IsolatedAsyncioTestCase):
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

    def _controller(self):
        with mock.patch.dict(sys.modules, {
            "open_xiaoai_server": mock.Mock(),
            "core.utils.config": mock.Mock(),
        }):
            from core.external_conversation import ExternalConversationController

        class Controller(ExternalConversationController):
            MANAGER = mock.Mock()

        controller = Controller()
        controller.config = mock.Mock()
        controller.config.get_app_config.return_value = 5
        controller._loop = asyncio.get_running_loop()
        return controller

    def _detect(self, frames, probability):
        GlobalStream.input(frames)
        self.model.vad.return_value = probability
        with mock.patch.object(self.module.time, "sleep", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                self.vad._detection_loop()

    async def test_cancelled_wait_cannot_pause_the_next_recording(self):
        controller = self._controller()
        for wait in (controller._wait_for_speech, controller._wait_for_silence):
            old = asyncio.create_task(wait(self.vad))
            await asyncio.sleep(0)
            self.assertFalse(self.vad.paused)
            # Queue the new owner before the cancelled task executes its cleanup.
            new = asyncio.create_task(controller._wait_for_speech(self.vad))
            old.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await old
            self.assertEqual(self.vad.target, "speech")
            self.assertIsNotNone(controller._vad_future)
            for _ in range(8):
                self._detect(self.speech, 1.0)
            self.assertEqual(self.vad.target, "silence")
            self._detect(self.speech, 1.0)
            for _ in range(16):
                self._detect(self.silence, 0.0)
            result = await asyncio.wait_for(new, timeout=1)
            self.assertEqual(result, self.speech * 9 + self.silence * 16)
            self.assertTrue(self.vad.paused)
            self.events.on_speech.assert_not_called()
            self.events.on_silence.assert_not_called()

    async def test_cancel_during_recording_releases_stream(self):
        controller = self._controller()
        task = asyncio.create_task(controller._wait_for_speech(self.vad))
        await asyncio.sleep(0)
        for _ in range(8):
            self._detect(self.speech, 1.0)
        self.assertEqual(self.vad.target, "silence")
        controller._cancel_vad_future()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.vad.stream.is_active())
        self.assertIsNone(self.vad._on_frame)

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

    def test_short_noise_cannot_extend_pre_roll_past_one_second(self):
        self.vad.resume("speech")
        self.vad._handle_speech_frame(self.speech)
        for _ in range(312):
            self.vad._handle_silence_frame(self.silence)
        self.assertFalse(self.vad.speech_frames)
        self.assertEqual(len(self.vad.silence_frames), 2 * self.vad.sample_rate)
        for _ in range(8):
            self.vad._handle_speech_frame(self.speech)
        self.events.on_speech.assert_called_once_with(
            bytes(2 * self.vad.sample_rate) + self.speech * 8
        )

    def test_recent_short_speech_is_preserved_once_in_pre_roll(self):
        self.vad.resume("speech")
        for _ in range(3):
            self.vad._handle_silence_frame(self.silence)
            self.vad._handle_speech_frame(self.speech)
        self.vad._handle_silence_frame(self.silence)
        for _ in range(8):
            self.vad._handle_speech_frame(self.speech)
        self.events.on_speech.assert_called_once_with(
            (self.silence + self.speech) * 3 + self.silence + self.speech * 8
        )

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
