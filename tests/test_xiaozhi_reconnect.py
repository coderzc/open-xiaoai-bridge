"""回归测试：WebSocket 通道关闭/重连行为。

对应两个缺陷：
1. 服务端正常关闭连接时，``async for`` 是迭代自然结束而不抛异常，
   ``connected`` 会停留在 True，导致 ``is_audio_channel_opened()`` 误判。
2. 心跳任务只由 ``open_audio_channel()`` 启动，而后者唯一的调用点在心跳
   自己的异常分支里，保活与重连链路永远不会运行。
"""

import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class _State:
    """替代 websockets.protocol.State。"""

    OPEN = "OPEN"
    CLOSED = "CLOSED"


class _FakeWS:
    def __init__(self, state=_State.CLOSED):
        self.state = state

    def __aiter__(self):
        return self

    async def __anext__(self):
        # 模拟服务端正常关闭：迭代自然结束，不抛异常
        raise StopAsyncIteration

    async def close(self):
        pass

    async def send(self, _data):
        pass

    async def ping(self):
        pass


def _load_module():
    """在隔离的 stub 环境里加载 websocket_protocol.py。"""
    saved = {}
    stubs = {}

    def fake(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        stubs[name] = mod

    fake("websockets")
    fake("websockets.protocol", State=_State)
    fake("core")
    fake("core.ref", get_xiaozhi=lambda: None)
    fake(
        "core.services",
    )
    fake(
        "core.services.protocols",
    )
    fake("core.services.protocols.protocol", Protocol=type("Protocol", (), {}))
    fake("core.services.protocols.typing", DeviceState=types.SimpleNamespace(IDLE="idle"))
    fake(
        "core.utils",
    )
    fake(
        "core.utils.config",
        ConfigManager=type(
            "ConfigManager",
            (),
            {
                "instance": staticmethod(
                    lambda: types.SimpleNamespace(
                        get_config=lambda key: "",
                        get_client_id=lambda: "client",
                        get_device_id=lambda: "device",
                    )
                )
            },
        ),
    )
    fake("core.utils.logger", logger=types.SimpleNamespace(info=lambda *a, **k: None, error=lambda *a, **k: None))

    for name, mod in stubs.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    try:
        spec = importlib.util.spec_from_file_location(
            "ws_protocol_for_test",
            ROOT / "core/services/protocols/websocket_protocol.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class MessageHandlerFinallyTest(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()

    def test_connected_reset_when_server_closes_normally(self):
        """服务端正常关闭时，connected 必须被复位并通知上层。"""
        proto = self.module.WebsocketProtocol()
        proto.connected = True
        proto.websocket = _FakeWS(state=_State.CLOSED)

        closed = []
        proto.on_audio_channel_closed = lambda: closed.append(True)

        asyncio.run(proto._message_handler())

        self.assertFalse(proto.connected)
        self.assertEqual(len(closed), 1, "关闭回调应触发一次")

    def test_callback_not_duplicated_on_exception(self):
        """异常分支已通知过，finally 不应重复触发回调。"""

        class _BoomWS(_FakeWS):
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError("transport error")

        proto = self.module.WebsocketProtocol()
        proto.connected = True
        proto.websocket = _BoomWS()

        closed = []
        proto.on_audio_channel_closed = lambda: closed.append(True)

        asyncio.run(proto._message_handler())

        self.assertFalse(proto.connected)
        self.assertEqual(len(closed), 1, "回调不应重复触发")


class IsAudioChannelOpenedTest(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()

    def test_returns_false_when_socket_closed_despite_connected_flag(self):
        """connected 为 True 但底层 socket 已关闭时，必须返回 False。"""
        proto = self.module.WebsocketProtocol()
        proto.connected = True
        proto.websocket = _FakeWS(state=_State.CLOSED)

        self.assertFalse(proto.is_audio_channel_opened())

    def test_returns_true_when_socket_open(self):
        proto = self.module.WebsocketProtocol()
        proto.connected = True
        proto.websocket = _FakeWS(state=_State.OPEN)

        self.assertTrue(proto.is_audio_channel_opened())

    def test_returns_false_without_websocket(self):
        proto = self.module.WebsocketProtocol()
        proto.connected = True
        proto.websocket = None

        self.assertFalse(proto.is_audio_channel_opened())


class EnsureConnectedTest(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()

    def test_skips_reconnect_when_already_open(self):
        proto = self.module.WebsocketProtocol()
        proto.connected = True
        proto.websocket = _FakeWS(state=_State.OPEN)

        calls = []

        async def fake_connect():
            calls.append(True)
            return True

        proto.connect = fake_connect
        self.assertTrue(asyncio.run(proto.ensure_connected()))
        self.assertEqual(calls, [], "连接正常时不应重连")

    def test_reconnects_when_closed(self):
        proto = self.module.WebsocketProtocol()
        proto.connected = False
        proto.websocket = _FakeWS(state=_State.CLOSED)

        async def fake_connect():
            proto.websocket = _FakeWS(state=_State.OPEN)
            proto.connected = True
            return True

        proto.connect = fake_connect
        self.assertTrue(asyncio.run(proto.ensure_connected()))

    def test_returns_false_after_all_attempts_fail(self):
        proto = self.module.WebsocketProtocol()
        proto.connected = False
        proto.websocket = _FakeWS(state=_State.CLOSED)

        calls = []

        async def failing_connect():
            calls.append(True)
            return False

        proto.connect = failing_connect
        self.assertFalse(asyncio.run(proto.ensure_connected(attempts=2)))
        self.assertEqual(len(calls), 2)


class HeartbeatStartupTest(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()

    def test_ensure_heartbeat_is_idempotent(self):
        """重复调用只应启动一个心跳任务。"""
        proto = self.module.WebsocketProtocol()

        async def scenario():
            started = []

            async def fake_heartbeat():
                started.append(True)
                await asyncio.sleep(10)

            proto.heartbeat = fake_heartbeat
            proto._ensure_heartbeat()
            proto._ensure_heartbeat()
            proto._ensure_heartbeat()
            await asyncio.sleep(0.01)
            self.assertEqual(len(started), 1, "心跳任务只应启动一次")
            proto._heartbeat_task.cancel()
            try:
                await proto._heartbeat_task
            except asyncio.CancelledError:
                pass

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
