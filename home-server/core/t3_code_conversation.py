"""Continuous T3 Code conversation (local VAD + ASR by default, or XiaoAI native ASR)."""

import asyncio

from core.external_conversation import ExternalConversationController
from core.ref import get_app, get_speaker
from core.services.tts.router import TTSRouter
from core.t3_code import T3AuthError, auth_failure_reply, display_name, run_voice_task
from core.utils.config import ConfigManager
from core.utils.logger import logger


def _tts_settings():
    """Return (provider, speaker, speed); XiaoAI native TTS unless configured otherwise."""
    config = ConfigManager.instance().get_app_config("t3_code", {})
    provider = str(config.get("tts_provider") or "").strip()
    speaker = str(config.get("tts_speaker") or "").strip() or None
    if not provider and not speaker:
        provider = TTSRouter.XIAOAI_TTS_SPEAKER
    return provider, speaker, float(config.get("tts_speed", 1.0))


async def play_reply(text, playback_token=None):
    """Read a T3 Code reply with the configured TTS provider."""
    provider, speaker, speed = _tts_settings()
    await TTSRouter.play(
        text,
        configured_provider=provider,
        tts_speaker=speaker,
        tts_speed=speed,
        playback_token=playback_token,
        log_prefix="T3 Code",
    )


class T3ConversationBackend:
    _rule_prompt = None  # appended by run_voice_task for every T3 Code entry point
    _session_key = None

    @staticmethod
    def get_tts_speaker_for_session_key():
        return _tts_settings()[1]

    @staticmethod
    async def _play_response_with_tts(text, *, tts_speaker, playback_token):
        await play_reply(text, playback_token)

    @staticmethod
    async def send_and_play_reply(text, wait_response=False):
        # The app waits without a time limit and announces the result when the task ends
        get_app().submit_t3_voice_task(text, get_speaker())
        return text

    @staticmethod
    async def send(text, *, wait_response):
        try:
            return await run_voice_task(text)
        except TimeoutError:
            return f"等待{display_name()}超时，请打开{display_name()}查看任务状态。"
        except T3AuthError as exc:
            logger.warning(f"{exc}; run `uv run python -m core.t3_code` to authorize again", module="T3 Code Conv")
            return auth_failure_reply()
        except Exception as exc:
            logger.warning(f"Remote request failed: {type(exc).__name__}", module="T3 Code Conv")
            return f"暂时无法获取{display_name()}的回复，请打开任务线程查看。"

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
