"""Continuous T3 Code conversation (local VAD + ASR by default, or XiaoAI native ASR)."""

import asyncio

from core.external_conversation import ExternalConversationController
from core.ref import get_speaker
from core.t3_code import run_voice_task
from core.utils.logger import logger


class T3ConversationBackend:
    _rule_prompt = None
    _session_key = None

    @staticmethod
    async def send(text, *, wait_response):
        try:
            return await run_voice_task(text)
        except TimeoutError:
            return "等待 T3 Code 超时，请打开 T3 Code 查看任务状态。"
        except Exception as exc:
            logger.warning(f"Remote request failed: {type(exc).__name__}", module="T3 Code Conv")
            return "暂时无法获取 T3 Code 的回复，请打开任务线程查看。"

    # local_asr mode: submit without blocking, play the send sound, then wait for the reply
    @classmethod
    async def _send_and_track(cls, text):
        return asyncio.ensure_future(cls.send(text, wait_response=True))

    @staticmethod
    async def _wait_response(pending):
        return await pending


class T3CodeConversationController(ExternalConversationController):
    CONFIG_PREFIX = "t3_code"
    BACKEND_NAME = "T3 Code"
    LOG_MODULE = "T3 Code Conv"
    WAKEUP_SOURCE = "t3_code"
    MANAGER = T3ConversationBackend

    async def _play_tts(self, text):
        speaker = get_speaker()
        # Keep the default 10 minute timeout: long replies take minutes to read
        if speaker and not await speaker.play(text=text, blocking=True):
            logger.warning("Reply playback failed or timed out", module=self.LOG_MODULE)
