import asyncio
import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from core.services.audio.stream import MyStream
from core.services.protocols.typing import DeviceState


class SessionTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.vad = Mock()
        self.state = SimpleNamespace(OPEN="open", CLOSED="closed")
        self.dial = AsyncMock()
        modules = patch.dict(sys.modules, {
            "open_xiaoai_server": Mock(),
            "core.utils.config": Mock(),
            "core.services.audio.vad": SimpleNamespace(VAD=self.vad),
            "websockets": SimpleNamespace(connect=self.dial),
            "websockets.protocol": SimpleNamespace(State=self.state),
        })
        modules.start()
        self.addCleanup(modules.stop)
        for name in ("core.xiaozhi", "core.services.protocols.websocket_protocol"):
            sys.modules.pop(name, None)
        self.module = importlib.import_module("core.xiaozhi")
        self.client = self.module.XiaoZhi()
        self.client.set_app(SimpleNamespace(
            device_state=DeviceState.IDLE, loop=asyncio.get_running_loop()
        ))

    async def test_retry_and_concurrent_wakeup_share_one_connection(self):
        closed = asyncio.Event()

        async def messages():
            yield '{"type":"hello","transport":"websocket"}'
            await closed.wait()

        class Socket:
            state = "open"
            send = AsyncMock()

            def __aiter__(self):
                return messages()

            async def close(self):
                closed.set()

        self.dial.side_effect = [OSError("offline"), Socket()]
        with patch.object(self.client, "disconnect", new_callable=AsyncMock) as disconnect:
            opening = asyncio.create_task(self.client.connect())
            await asyncio.sleep(0)
            proto = self.client.protocol
            results = await asyncio.gather(opening, proto.ensure_connected())
            self.assertEqual(results, [True, True])
            disconnect.assert_not_called()
            self.assertEqual(self.dial.await_count, 2)
            self.assertTrue(proto.is_audio_channel_opened())
        await self.client.disconnect()
        self.assertTrue(closed.is_set())
        self.assertTrue(proto._heartbeat_task.done())
        self.assertFalse(await proto.ensure_connected())
        self.assertEqual(self.dial.await_count, 2)

    async def test_capture_survives_handshake_and_cancellation(self):
        stream = MyStream(16000, 1, 8, input=True, start=False)
        self.addCleanup(stream.close)
        codec = Mock(input_stream=stream, stop_streams=stream.stop_stream)
        self.client.set_audio_codec(codec)
        kws = Mock()
        prefix = Mock()
        protocol = self.client.protocol = AsyncMock()

        async def reconnect():
            stream.input(b"middle")
            self.client._on_audio_channel_closed()
            self.client._on_network_error("retry")
            self.client._on_audio_channel_opened()
            stream.input(b"end")
            return True

        protocol.ensure_connected.return_value = True

        async def vad_event(timeout=None):
            if timeout is not None:
                protocol.ensure_connected.side_effect = reconnect
                return "speech", b"start"
            self.assertEqual(self.client.device_state, DeviceState.LISTENING)
            prefix.assert_called_once_with(b"start")
            self.assertEqual(stream.read(), b"middleend")
            raise asyncio.CancelledError

        self.client._wait_vad_event = vad_event
        with patch.multiple(
            self.module, get_kws=lambda: kws, get_vad=lambda: self.vad,
            get_audio_codec=lambda: codec, get_speaker=lambda: None,
            set_speech_frames=prefix,
        ):
            with self.assertRaises(asyncio.CancelledError):
                await self.client.start_wakeup_session()
        kws.pause.assert_called_once()
        kws.resume.assert_called_once()
        self.assertFalse(stream.is_active())
