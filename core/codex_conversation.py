"""Codex continuous conversation controller."""

from core.codex import CodexManager
from core.external_conversation import ExternalConversationController


class CodexConversationController(ExternalConversationController):
    """Manages multi-turn conversation for Codex services."""

    CONFIG_PREFIX = "codex"
    BACKEND_NAME = "Codex"
    LOG_MODULE = "Codex Conv"
    WAKEUP_SOURCE = "codex"
    MANAGER = CodexManager
