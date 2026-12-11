import asyncio
import inspect
import json

import websockets
from websockets.protocol import State

from core.ref import get_xiaozhi
from core.services.protocols.protocol import Protocol
from core.services.protocols.typing import DeviceState
from core.utils.config import ConfigManager
from core.utils.logger import logger


class WebsocketProtocol(Protocol):
    def __init__(self):
        super().__init__()
        # 获取配置管理器实例
        self.config = ConfigManager.instance()
        self.websocket = None
        self.server_sample_rate = 24000
        self.server_frame_duration = 60
        self.server_frame_size = int(
            self.server_sample_rate * (self.server_frame_duration / 1000)
        )
        self.connected = False
        self.hello_received = None  # 初始化时先设为 None
        self._handler_task = None
        self._heartbeat_task = None
        self._connect_lock = None
        self.WEBSOCKET_URL = self.config.get_config("NETWORK.WEBSOCKET_URL")
        self.WEBSOCKET_ACCESS_TOKEN = self.config.get_config(
            "NETWORK.WEBSOCKET_ACCESS_TOKEN"
        )
        self.CLIENT_ID = self.config.get_client_id()
        self.DEVICE_ID = self.config.get_device_id()

    async def _close_websocket(self):
        if self.websocket:
            try:
                await self.websocket.close()
                self.websocket = None
                self.connected = False
            except Exception:
                pass

    async def _invoke_callback(self, callback, *args):
        """Run sync or async callbacks transparently."""
        if not callback:
            return None

        result = callback(*args)
        if inspect.isawaitable(result):
            return await result
        return result

    async def connect(self) -> bool:
        """连接到WebSocket服务器"""
        try:
            await self._close_websocket()
            self.WEBSOCKET_URL = self.config.get_config("NETWORK.WEBSOCKET_URL")
            self.WEBSOCKET_ACCESS_TOKEN = self.config.get_config(
                "NETWORK.WEBSOCKET_ACCESS_TOKEN"
            )
            self.CLIENT_ID = self.config.get_client_id()
            self.DEVICE_ID = self.config.get_device_id()

            # 在连接时创建 Event，确保在正确的事件循环中
            self.hello_received = asyncio.Event()

            # 配置连接
            headers = {
                "Authorization": f"Bearer {self.WEBSOCKET_ACCESS_TOKEN}",
                "Protocol-Version": "1",
                "Device-Id": self.DEVICE_ID,  # 获取设备MAC地址
                "Client-Id": self.CLIENT_ID,
            }

            # 建立WebSocket连接
            self.websocket = await websockets.connect(
                uri=self.WEBSOCKET_URL, additional_headers=headers
            )

            # Cancel stale handler task from previous connection
            if self._handler_task and not self._handler_task.done():
                self._handler_task.cancel()

            # 启动消息处理循环
            self._handler_task = asyncio.create_task(self._message_handler())

            # 发送客户端hello消息
            hello_message = {
                "type": "hello",
                "version": 1,
                "transport": "websocket",
                "audio_params": {
                    "format": "opus",
                    "sample_rate": 16000,
                    "channels": 1,
                    "frame_duration": 60,
                },
            }
            await self.send_text(json.dumps(hello_message))

            # 等待服务器hello响应
            try:
                await asyncio.wait_for(self.hello_received.wait(), timeout=10.0)
                self.connected = True
                logger.info(f"[xiaozhi-esp32-server] 连接 {self.WEBSOCKET_URL} 成功")
                # 心跳负责空闲期的保活。此前只有 open_audio_channel() 会启动它，
                # 而 open_audio_channel() 唯一的调用点在 heartbeat 自己的异常分支里，
                # 相当于两边互相等待，保活从未真正生效。
                self._ensure_heartbeat()
                return True
            except asyncio.TimeoutError:
                if self.on_network_error:
                    self.on_network_error("等待响应超时")
                return False
        except Exception as e:
            if self.on_network_error:
                self.on_network_error(f"无法连接服务: {str(e)}")
            return False

    async def _message_handler(self):
        """处理接收到的WebSocket消息"""
        try:
            async for message in self.websocket:
                if isinstance(message, str):
                    try:
                        data = json.loads(message)
                        session_id = data.get("session_id")
                        if session_id and session_id != self.session_id:
                            self.session_id = session_id
                            logger.info(
                                f"[xiaozhi-esp32-server] Updated session_id: {session_id}"
                            )
                        msg_type = data.get("type")
                        if msg_type == "hello":
                            await self._handle_server_hello(data)
                        else:
                            if self.on_incoming_json:
                                self.on_incoming_json(data)
                    except json.JSONDecodeError:
                        pass
                elif self.on_incoming_audio:
                    self.on_incoming_audio(message)
        except Exception as exc:
            logger.error(
                f"[xiaozhi-esp32-server] Message handler stopped: {type(exc).__name__}: {exc}"
            )
            self.connected = False
            if self.on_audio_channel_closed:
                await self._invoke_callback(self.on_audio_channel_closed)
        finally:
            # 服务端正常关闭连接（1000/1005）时，上面的 async for 是迭代自然结束，
            # 不会进入 except，connected 会一直停留在 True。这里兜底复位，否则
            # is_audio_channel_opened() 会误判通道仍然可用，后续发送全部失败。
            if self.connected:
                self.connected = False
                if self.on_audio_channel_closed:
                    await self._invoke_callback(self.on_audio_channel_closed)

    async def send_audio(self, frames: list[bytes]):
        """发送音频数据"""
        if not self.is_audio_channel_opened():  # 使用已有的 is_connected 方法
            return

        try:
            for frame in frames:
                await self.websocket.send(frame)
        except Exception as exc:
            logger.error(
                f"[xiaozhi-esp32-server] Failed to send audio: {type(exc).__name__}: {exc}"
            )

    async def send_text(self, message: str):
        """发送文本消息"""
        if self.websocket:
            try:
                await self.websocket.send(message)
            except Exception as e:
                raise e

    def is_audio_channel_opened(self) -> bool:
        """检查音频通道是否打开"""
        if self.websocket is None or not self.connected:
            return False
        # connected 标志本身不可靠（服务端正常关闭时不会被复位），因此再读一次
        # 底层连接状态，避免拿着一个已经关闭的 socket 继续发消息。
        return self.websocket.state is State.OPEN

    async def open_audio_channel(self):
        self._ensure_heartbeat()
        await self.connect()

    def _ensure_heartbeat(self):
        """启动心跳任务（幂等）。"""
        task = self._heartbeat_task
        if task is not None and not task.done():
            return
        self._heartbeat_task = asyncio.create_task(self.heartbeat())

    def _get_connect_lock(self) -> asyncio.Lock:
        # 延迟创建，确保 Lock 绑定在真正使用它的事件循环上。
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        return self._connect_lock

    async def ensure_connected(self, attempts: int = 3) -> bool:
        """确保连接可用，已断开时尝试重连。

        小智服务端会在连接空闲一段时间后主动关闭它。发送任何消息前先调用本方法，
        可以避免把消息发到一个已经失效的 socket 上，进而抛出 ConnectionClosedOK
        终止整个会话。
        """
        if self.is_audio_channel_opened():
            return True

        async with self._get_connect_lock():
            # 等锁期间可能已被其他协程重连成功
            if self.is_audio_channel_opened():
                return True

            for i in range(attempts):
                logger.info(
                    f"[xiaozhi-esp32-server] 连接不可用，尝试重连 ({i + 1}/{attempts})"
                )
                try:
                    if await self.connect():
                        logger.info("[xiaozhi-esp32-server] 重连成功")
                        return True
                except Exception as exc:
                    logger.error(
                        f"[xiaozhi-esp32-server] 重连失败: "
                        f"{type(exc).__name__}: {exc}"
                    )
                if i + 1 < attempts:
                    await asyncio.sleep(min(2**i, 8))
        return False

    async def _handle_server_hello(self, data: dict):
        """处理服务器的 hello 消息

        解析服务器返回的 hello 消息，设置相关参数并通知音频通道已打开

        Args:
            data: 服务器返回的 hello 消息数据
        """
        try:
            # 验证传输方式
            transport = data.get("transport")
            if not transport or transport != "websocket":
                return

            # TODO 使用默认的 24k 采样率
            # xiaozhi-esp32-server 返回的参数是 16k 采样率，但实际用的是 24k 采样率

            # 获取音频参数
            # audio_params = data.get("audio_params")
            # if audio_params:
            #     # 获取服务器的采样率
            #     sample_rate = audio_params.get("sample_rate")
            #     if sample_rate:
            #         self.server_sample_rate = sample_rate
            #     frame_duration = audio_params.get("frame_duration")
            #     if frame_duration:
            #         self.server_frame_duration = frame_duration
            #     self.server_frame_size = int(
            #         self.server_sample_rate * (self.server_frame_duration / 1000)
            #     )

            # 设置 hello 接收事件
            self.hello_received.set()

            # 通知音频通道已打开
            if self.on_audio_channel_opened:
                await self._invoke_callback(self.on_audio_channel_opened)

        except Exception as e:
            if self.on_network_error:
                self.on_network_error(f"处理服务器响应失败: {str(e)}")

    _reconnect_attempts = 0

    async def close_audio_channel(self):
        """关闭音频通道"""
        if self.websocket:
            try:
                await self.websocket.close()
                self.websocket = None
                self.connected = False
                if self.on_audio_channel_closed:
                    await self._invoke_callback(self.on_audio_channel_closed)
            except Exception:
                pass

        self._reconnect_attempts += 1
        delay = min(5 * (2 ** (self._reconnect_attempts - 1)), 60)
        logger.info(
            f"[xiaozhi-esp32-server] {self.WEBSOCKET_URL} 通道被关闭, "
            f"{delay}s 后尝试重连 (第 {self._reconnect_attempts} 次)..."
        )
        await asyncio.sleep(delay)
        success = await self.connect()
        if success:
            self._reconnect_attempts = 0

    async def heartbeat(self):
        while True:
            if self.websocket and get_xiaozhi().device_state == DeviceState.IDLE:
                try:
                    await self.websocket.ping()
                except Exception:
                    logger.error(
                        "发送心跳失败，准备重连",
                        module="xiaozhi-esp32-server",
                    )
                    # 发送心跳失败，重新连接
                    await self.ensure_connected()
            await asyncio.sleep(1)
