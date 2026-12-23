import asyncio
import re

from core.ref import (
    get_app,
    get_kws,
    get_speaker,
    get_xiaozhi,
)
from core.services.playlist import PlaylistManager
from core.services.protocols.typing import AbortReason
from core.utils.config import ConfigManager
from core.utils.logger import logger


_T3_VOICE_COMMAND = re.compile(r"^让\s*(?:T\s*3(?:\s*Code)?|提三)\s*[，,:：]?\s*(.*)$", re.I)
_T3_CONVERSATION_COMMAND = re.compile(r"^召唤\s*(?:T\s*3(?:\s*Code)?|提三)[。！？!?]?$", re.I)


class WakeupSessionManager:
    """Dispatches wakeup events to XiaoZhi or external backend controllers."""

    def __init__(self):
        self.config = ConfigManager.instance()
        self._openclaw_controller = None
        self._openclaw_task: asyncio.Task | None = None
        self._openai_controller = None
        self._openai_task: asyncio.Task | None = None
        self._qwenpaw_controller = None
        self._qwenpaw_task: asyncio.Task | None = None
        self._t3_controller = None
        self._t3_conversation_task: asyncio.Task | None = None
        self._xiaozhi_future: asyncio.Future | None = None

    def _get_loop(self):
        app = get_app()
        if app:
            return app.loop
        from core.xiaoai import XiaoAI
        return XiaoAI.async_loop

    async def _stop_device_playback(self):
        """Stop all audio playback on the device and restart recording.

        - killall tts_play.sh miplayer: stop blocking TTS (tts_play.sh + child miplayer)
        - mphelper pause: stop non-blocking TTS (mibrain text_to_speech via mediaplayer)
        - stop_playing: kill aplay (our PCM channel)
        - start_playing / start_recording: restart audio streams
        """
        speaker = get_speaker()
        if speaker:
            await speaker.stop_device_audio()
            import open_xiaoai_server
            await open_xiaoai_server.start_recording()
            return

        import open_xiaoai_server
        await open_xiaoai_server.stop_playing()
        await open_xiaoai_server.start_recording()

    async def _interrupt_device_playback(self, reason: str):
        """在业务主循环上挂起队列并按顺序停止设备播放。"""
        loop = self._get_loop()
        if loop is None or loop is asyncio.get_running_loop():
            await PlaylistManager.instance().interrupt(reason, self._stop_device_playback)
            return
        if not loop.is_running():
            await self._stop_device_playback()
            return
        coro = PlaylistManager.instance().interrupt(reason, self._stop_device_playback)
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))

    def on_interrupt(self):
        logger.info("[Wakeup] XiaoAI wakeup — interrupting active sessions")

        loop = self._get_loop()

        # Stop XiaoZhi wakeup session (cancels futures + aborts server audio)
        if self._xiaozhi_future and not self._xiaozhi_future.done():
            self._xiaozhi_future.cancel()
        self._xiaozhi_future = None
        xiaozhi = get_xiaozhi()
        if xiaozhi:
            xiaozhi.stop_wakeup_session()

        # Stop external backend conversations (cancels VAD + stops TTS stream + kills aplay)
        self._stop_external_sessions(cancel_tasks=True)

        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._interrupt_device_playback("wakeup_interrupt"), loop
            )

        from core.xiaoai import XiaoAI
        XiaoAI.stop_conversation()

    @staticmethod
    def _cancel_task_threadsafe(task: asyncio.Task | None) -> bool:
        """取消任务；任务可能运行在 MainApp.loop 或 XiaoAI.async_loop 上，需投递到其所属 loop。"""
        if not task or task.done():
            return False
        task_loop = task.get_loop()
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if task_loop is running_loop:
            task.cancel()
        elif not task_loop.is_closed():
            task_loop.call_soon_threadsafe(task.cancel)
        return True

    def _stop_external_sessions(self, cancel_tasks: bool) -> bool:
        """停止 OpenClaw / OpenAI / QwenPaw / T3 连续对话，返回是否有会话被停止。"""
        stopped = False
        for controller, task in (
            (self._openclaw_controller, self._openclaw_task),
            (self._openai_controller, self._openai_task),
            (self._qwenpaw_controller, self._qwenpaw_task),
        ):
            if controller and controller.is_active():
                controller.stop()
                stopped = True
            if cancel_tasks and self._cancel_task_threadsafe(task):
                stopped = True
        return self._stop_t3_conversation() or stopped

    async def stop_external_conversations(self):
        """停止外部连续对话（播放媒体前调用，避免音乐被 VAD/ASR 误识别为新一轮对话）。

        有会话被停止时，同时停掉其正在播放的 TTS 并恢复录音通道（KWS 依赖录音）。
        """
        if not self._stop_external_sessions(cancel_tasks=True):
            return
        try:
            await self._stop_device_playback()
        except Exception as exc:
            logger.debug(f"[Wakeup] Failed to reset device audio after stopping conversation: {exc}")

    def on_wakeup(self):
        logger.info("[Wakeup] Wakeup session started")
        xiaozhi = get_xiaozhi()
        if xiaozhi:
            xiaozhi._is_first_round = True
            future = asyncio.run_coroutine_threadsafe(
                xiaozhi.start_wakeup_session(), self._get_loop()
            )
            self._xiaozhi_future = future

            def _clear_future(done_future):
                if self._xiaozhi_future is done_future:
                    self._xiaozhi_future = None
                # 协程内部抛出的异常不会自动冒泡，这里主动读一次并记录，
                # 否则会话失败（例如 WS 已被服务端关闭）完全是静默的。
                if done_future.cancelled():
                    return
                exc = done_future.exception()
                if exc is not None:
                    logger.error(
                        f"[Wakeup] XiaoZhi session failed: "
                        f"{type(exc).__name__}: {exc}",
                        module="Wakeup",
                    )

            future.add_done_callback(_clear_future)

    def on_speech(self, speech_buffer: bytes):
        """Called by VAD when speech is detected."""
        pass

    def on_silence(self):
        """Called by VAD when silence is detected."""
        pass

    def consume_xiaoai_asr_result(
        self,
        dialog_id: str,
        text: str,
        is_final,
        is_vad_begin,
    ) -> bool:
        """Route XiaoAI native ASR results to the active external backend controller."""
        for controller in (
            self._openclaw_controller,
            self._openai_controller,
            self._qwenpaw_controller,
            self._t3_controller,
        ):
            if controller and controller.is_active():
                return controller.consume_xiaoai_recognize_result(
                    dialog_id=dialog_id,
                    text=text,
                    is_final=is_final,
                    is_vad_begin=is_vad_begin,
                )
        return False

    async def wakeup(self, text, source):
        before_wakeup = self.config.get_app_config("wakeup.before_wakeup")
        kws = get_kws()
        logger.debug(f"[Wakeup] Received wakeup request from {source}: {text}")

        # Reset session_key to config default before each wakeup,
        # so paths that don't call set_openclaw_session_key() always use the default.
        from core.openclaw import OpenClawManager
        default_session_key = self.config.get_app_config("openclaw", {}).get(
            "session_key", "agent:main:open-xiaoai-bridge"
        )
        OpenClawManager._session_key = default_session_key
        from core.openai import OpenAIManager
        default_openai_session_key = self.config.get_app_config(
            "openai", {}
        ).get("session_key", "agent:default:open-xiaoai-bridge")
        OpenAIManager._session_key = default_openai_session_key
        from core.qwenpaw import QwenPawManager
        default_qwenpaw_session_key = self.config.get_app_config(
            "qwenpaw", {}
        ).get("session_key", "agent:default:open-xiaoai-bridge")
        QwenPawManager._session_key = default_qwenpaw_session_key

        if kws:
            kws.pause()
        try:
            speaker = get_speaker()
            app = get_app()
            should_start_t3 = False
            if source == "xiaoai" and app.is_t3_enabled():
                native_text = text.strip()
                command = _T3_VOICE_COMMAND.match(native_text)
                if command or _T3_CONVERSATION_COMMAND.fullmatch(native_text):
                    await speaker.abort_xiaoai()
                    prompt = command[1].strip() if command else ""
                    if prompt:
                        app.submit_t3_voice_task(prompt, speaker)
                        return
                    should_start_t3 = True
            should_wakeup = "t3_code" if should_start_t3 else await before_wakeup(speaker, text, source, app)
        finally:
            if kws:
                kws.resume()
        logger.info(f"[Wakeup] before_wakeup returned: {should_wakeup}")
        if should_wakeup is not None:
            await self.reset_all_sessions()

        if should_wakeup == "openclaw":
            await self._start_openclaw_conversation()
        elif should_wakeup == "openai":
            await self._start_openai_conversation()
        elif should_wakeup == "qwenpaw":
            await self._start_qwenpaw_conversation()
        elif should_wakeup == "t3_code":
            app.start_t3_conversation()
        elif should_wakeup == "xiaozhi":
            self.on_wakeup()

    async def _start_openclaw_conversation(self):
        """Start an OpenClaw continuous conversation session.

        This runs independently of the XiaoZhi session state machine.
        KWS is paused during the conversation and resumed when done.
        """
        from core.openclaw_conversation import OpenClawConversationController

        kws = get_kws()
        if kws:
            kws.pause()
        try:
            self._openclaw_controller = OpenClawConversationController()
            self._openclaw_task = asyncio.create_task(self._openclaw_controller.start())
            await self._openclaw_task
        except asyncio.CancelledError:
            pass  # interrupted cleanly by on_interrupt
        except Exception as exc:
            logger.error(
                f"[Wakeup] OpenClaw conversation failed: {type(exc).__name__}: {exc}",
                module="Wakeup",
            )
        finally:
            self._openclaw_controller = None
            self._openclaw_task = None
            if kws:
                kws.resume()

    async def _start_openai_conversation(self):
        """Start an OpenAI-compatible continuous conversation session."""
        from core.openai_conversation import OpenAIConversationController

        kws = get_kws()
        if kws:
            kws.pause()
        try:
            self._openai_controller = OpenAIConversationController()
            self._openai_task = asyncio.create_task(self._openai_controller.start())
            await self._openai_task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                f"[Wakeup] OpenAI conversation failed: {type(exc).__name__}: {exc}",
                module="Wakeup",
            )
        finally:
            self._openai_controller = None
            self._openai_task = None
            if kws:
                kws.resume()

    async def _start_qwenpaw_conversation(self):
        """Start a QwenPaw continuous conversation session."""
        from core.qwenpaw_conversation import QwenPawConversationController

        kws = get_kws()
        if kws:
            kws.pause()
        try:
            self._qwenpaw_controller = QwenPawConversationController()
            self._qwenpaw_task = asyncio.create_task(self._qwenpaw_controller.start())
            await self._qwenpaw_task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                f"[Wakeup] QwenPaw conversation failed: {type(exc).__name__}: {exc}",
                module="Wakeup",
            )
        finally:
            self._qwenpaw_controller = None
            self._qwenpaw_task = None
            if kws:
                kws.resume()

    async def reset_all_sessions(self):
        """Reset all active sessions before starting a new one.

        Stops XiaoAI continuous conversation, interrupts any active XiaoZhi
        session, and stops any external backend continuous conversation.
        """
        from core.xiaoai import XiaoAI
        from core.ref import get_xiaozhi

        # Stop XiaoAI continuous conversation
        XiaoAI.stop_conversation()

        # Interrupt active XiaoZhi session
        xiaozhi = get_xiaozhi()
        if xiaozhi and xiaozhi.is_connected():
            try:
                await xiaozhi.send_abort_speaking(AbortReason.ABORT)
            except Exception:
                pass

        # Stop external backend conversations (also stops their TTS streams)
        self._stop_external_sessions(cancel_tasks=False)

        # Stop all audio playback on the device
        await self._interrupt_device_playback("reset_all_sessions")

        logger.debug("[Wakeup] All sessions reset")

    async def start_t3_conversation(self):
        """Run a T3 voice session on the application loop."""
        from core.t3_code_conversation import T3CodeConversationController

        previous = self._t3_conversation_task
        if previous is not None:
            if not previous.cancelling():
                return
            await asyncio.gather(previous, return_exceptions=True)
            if self._t3_conversation_task is not None:
                return
        kws = get_kws()
        if kws:
            kws.pause()
        self._t3_controller = T3CodeConversationController()
        self._t3_conversation_task = asyncio.current_task()
        try:
            await self._t3_controller.start()
        finally:
            self._t3_controller = None
            self._t3_conversation_task = None
            if kws:
                kws.resume()

    def _stop_t3_conversation(self) -> bool:
        return self._cancel_task_threadsafe(self._t3_conversation_task)


EventManager = WakeupSessionManager()
