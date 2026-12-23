"""Authenticated Codex app-server client for speaker conversations."""

import asyncio
import json
import uuid
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus, WebSocketException

from core.utils.config import ConfigManager
from core.utils.logger import logger

_REQUEST_ERRORS = (
    OSError,
    WebSocketException,
    RuntimeError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
)


class _MissingThread(Exception):
    pass


class _DirectConnect(connect):
    def process_redirect(self, exc):
        # Never forward the bearer credential to a redirect target.
        return exc


class CodexClient:
    """One active voice turn at a time, with thread IDs scoped to the remote workspace."""

    def __init__(self, config: dict, sessions_file=Path("app/codex/sessions.json")):
        self.url = config.get("url", "")
        self.token = (config.get("token") or "").strip()
        endpoint = urlsplit(self.url)
        if (
            endpoint.scheme not in ("ws", "wss")
            or not endpoint.hostname
            or endpoint.username
        ):
            raise ValueError("Invalid codex.url")
        if not self.token or any(c.isspace() for c in self.token):
            raise ValueError("Missing or invalid CODEX_TOKEN")
        if endpoint.query or endpoint.fragment or endpoint.password:
            raise ValueError("Use CODEX_TOKEN for credentials, not URL parameters")
        self.timeout = float(config.get("response_timeout", 120))
        sandbox = config.get("sandbox", "read-only")
        if sandbox not in ("read-only", "workspace-write", "danger-full-access"):
            raise ValueError(
                "codex.sandbox must be read-only, workspace-write or danger-full-access"
            )
        self.options = {"sandbox": sandbox, "approvalPolicy": "never"}
        for key in ("cwd", "model"):
            if config.get(key):
                self.options[key] = config[key]
        self.sessions_file = (
            sessions_file if config.get("persist_session", True) else None
        )
        self.sessions = {}
        self.dirty = False
        self.ws = None
        self.loaded_key = None
        self.request_id = 0
        self.lock = asyncio.Lock()

    def _read_sessions(self):
        if not self.sessions_file or not self.sessions_file.exists():
            return {}
        data = json.loads(self.sessions_file.read_text(encoding="utf8"))
        if not isinstance(data, dict) or not all(
            isinstance(v, str) for v in data.values()
        ):
            raise ValueError("Invalid Codex session store")
        return data

    def _save_sessions(self, snapshot):
        path = self.sessions_file
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(snapshot), encoding="utf8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    async def _send(self, message):
        await self.ws.send(json.dumps(message))

    async def _receive(self):
        while True:
            message = json.loads(await self.ws.recv())
            if "method" not in message or "id" not in message:
                return message
            # The speaker cannot grant approvals or answer interactive tool requests.
            await self._send(
                {
                    "id": message["id"],
                    "error": {
                        "code": -32601,
                        "message": "Interactive requests are disabled",
                    },
                }
            )

    async def _rpc(self, method, params):
        self.request_id += 1
        request_id = self.request_id
        await self._send({"id": request_id, "method": method, "params": params})
        while True:
            message = await self._receive()
            if message.get("id") != request_id:
                continue
            if "error" in message:
                error = message["error"]
                if method == "thread/resume" and error.get("message", "").startswith(
                    "no rollout found for thread id "
                ):
                    raise _MissingThread()
                raise RuntimeError(f"{method} failed ({error.get('code')})")
            return message["result"]

    async def _thread(self, key):
        if self.ws is None or self.ws.close_code is not None:
            self.loaded_key = None
            self.ws = await _DirectConnect(
                self.url,
                additional_headers={"Authorization": f"Bearer {self.token}"},
                open_timeout=10,
                close_timeout=2,
                max_size=16 * 1024 * 1024,
            )
            await self._rpc(
                "initialize",
                {"clientInfo": {"name": "open_xiaoai_bridge", "version": "1.0"}},
            )
            await self._send({"method": "initialized"})
        if self.loaded_key == key:
            return self.sessions[key]
        if not self.sessions:
            self.sessions = await asyncio.to_thread(self._read_sessions)
        thread_id = self.sessions.get(key)
        if thread_id:
            try:
                await self._rpc(
                    "thread/resume",
                    {**self.options, "threadId": thread_id, "excludeTurns": True},
                )
            except _MissingThread:
                logger.warning(
                    "[Codex] Remote thread no longer exists, starting a new one"
                )
                thread_id = None
        if not thread_id:
            result = await self._rpc("thread/start", self.options)
            thread_id = result["thread"]["id"]
            self.sessions[key] = thread_id
            self.dirty = True
        self.loaded_key = key
        return thread_id

    async def _answer(self, thread_id, turn_id):
        answer = None
        while True:
            event = await self._receive()
            params = event.get("params", {})
            if params.get("threadId") != thread_id:
                continue
            if (
                event.get("method") == "item/completed"
                and params.get("turnId") == turn_id
            ):
                item = params["item"]
                if item["type"] == "agentMessage" and item.get("phase") in (
                    None,
                    "final_answer",
                ):
                    answer = item.get("text", "").strip()
            if event.get("method") == "turn/completed":
                turn = params["turn"]
                if turn["id"] == turn_id:
                    if turn["status"] != "completed":
                        logger.warning(f"[Codex] Turn ended: {turn['status']}")
                        return None
                    return answer or None

    async def _interrupt(self, thread_id, start):
        # A cancellation may race the turn/start response. Recover its ID first.
        try:
            async with asyncio.timeout(3):
                result = await start
                await self._rpc(
                    "turn/interrupt",
                    {"threadId": thread_id, "turnId": result["turn"]["id"]},
                )
        except _REQUEST_ERRORS as exc:
            logger.warning(f"[Codex] Interrupt failed: {type(exc).__name__}")
        finally:
            if not start.done():
                start.cancel()

    async def _persist(self):
        if not self.sessions_file or not self.dirty:
            return
        try:
            await asyncio.to_thread(self._save_sessions, self.sessions.copy())
            self.dirty = False
        except OSError as exc:
            logger.warning(f"[Codex] Cannot save session: {type(exc).__name__}")

    async def run(self, session_key, text):
        key = json.dumps([self.url, self.options.get("cwd"), session_key])
        async with self.lock:
            try:
                async with asyncio.timeout(self.timeout):
                    thread_id = await self._thread(key)
                    start = asyncio.create_task(
                        self._rpc(
                            "turn/start",
                            {
                                "threadId": thread_id,
                                "input": [{"type": "text", "text": text}],
                            },
                        )
                    )
                    try:
                        result = await asyncio.shield(start)
                        await self._persist()
                        return await self._answer(thread_id, result["turn"]["id"])
                    except asyncio.CancelledError:
                        await self._interrupt(thread_id, start)
                        raise
            except asyncio.CancelledError:
                await self.close()
                raise
            except InvalidStatus as exc:
                logger.error(
                    f"[Codex] WebSocket handshake failed: HTTP {exc.response.status_code}"
                )
            except RuntimeError as exc:
                logger.error(f"[Codex] {exc}")
            except _REQUEST_ERRORS as exc:
                logger.error(f"[Codex] Request failed: {type(exc).__name__}")
            await self.close()
            return None

    async def close(self):
        if self.ws is not None:
            await self.ws.close()
            self.ws = None


class CodexManager:
    _client: CodexClient | None = None
    _session_key = "default"
    _rule_prompt = ""
    _tasks: ClassVar[set[asyncio.Task]] = set()
    _playback_token = None

    @classmethod
    def initialize_from_config(cls):
        config = ConfigManager.instance().get_app_config("codex", {})
        cls._client = CodexClient(config)
        cls._session_key = config.get("session_key", "default")
        cls._rule_prompt = config.get("rule_prompt", "")

    @classmethod
    def is_enabled(cls):
        return cls._client is not None

    @classmethod
    def interrupt(cls):
        for task in cls._tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        if cls._playback_token is not None:
            import open_xiaoai_server

            open_xiaoai_server.stop_tts_playback(cls._playback_token)
            cls._playback_token = None

    @classmethod
    async def close(cls):
        cls.interrupt()
        await asyncio.gather(*cls._tasks, return_exceptions=True)
        if cls._client:
            await cls._client.close()
            cls._client = None

    @classmethod
    async def _send_and_track(cls, text, play=False):
        if not cls._client or not text.strip():
            return None
        key = cls._session_key
        client = cls._client

        async def run():
            response = await client.run(key, text)
            if play and response:
                import open_xiaoai_server

                token = open_xiaoai_server.begin_playback_session()
                cls._playback_token = token
                try:
                    await cls._play_response_with_tts(
                        response, cls.get_tts_speaker_for_session_key(key), token
                    )
                except (RuntimeError, OSError, ValueError, TypeError) as exc:
                    logger.error(f"[Codex] Playback failed: {type(exc).__name__}")
                finally:
                    if cls._playback_token == token:
                        cls._playback_token = None
            return response

        task = asyncio.create_task(run(), name=uuid.uuid4().hex)
        cls._tasks.add(task)
        task.add_done_callback(cls._tasks.discard)
        return task

    @classmethod
    async def _wait_response(cls, task):
        return await task

    @classmethod
    async def send(cls, text, wait_response=False, *, play=False):
        task = await cls._send_and_track(text, play)
        if not task:
            return None
        return await task if wait_response else task.get_name()

    @classmethod
    def get_tts_speaker_for_session_key(cls, session_key=None):
        config = ConfigManager.instance().get_app_config("codex", {})
        speakers = config.get("session_tts_speakers", {})
        return speakers.get(session_key or cls._session_key) or config.get(
            "tts_speaker", "xiaoai"
        )

    @classmethod
    async def _play_response_with_tts(cls, text, tts_speaker=None, playback_token=None):
        from core.services.tts.router import TTSRouter

        config = ConfigManager.instance().get_app_config("codex", {})
        await TTSRouter.play(
            text,
            configured_provider=config.get("tts_provider"),
            tts_speaker=tts_speaker,
            tts_speed=float(config.get("tts_speed", 1)),
            playback_token=playback_token,
            log_prefix="Codex",
        )
