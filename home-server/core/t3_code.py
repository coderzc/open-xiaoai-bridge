"""Direct T3 Code MCP connection for one-shot voice tasks."""

import asyncio
from base64 import urlsafe_b64decode
from contextlib import asynccontextmanager
from getpass import getpass
import ipaddress
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientMetadata
from pydantic import AnyUrl

from core.utils.config_loader import ensure_config_module_loaded


class T3CodeError(Exception):
    """An unusable T3 Code configuration or response."""


class T3AuthError(T3CodeError):
    """Authorization is missing, expired or revoked; only a new login helps."""


_thread_creation_lock = asyncio.Lock()
# Counts voice commands, so a waiter can tell that a newer one interrupted its run
_latest_command = 0


DEFAULT_RULE_PROMPT = "请提供一段简短的中文语音摘要，说明实际结果以及是否需要用户处理。"


def rule_prompt():
    """Instruction appended to every voice command; an empty string disables it."""
    config = ensure_config_module_loaded().APP_CONFIG.get("t3_code", {})
    return str(config.get("rule_prompt", DEFAULT_RULE_PROMPT) or "").strip()


def display_name():
    """Name used for T3 Code in spoken messages."""
    return setting("name") or "T3 Code"


def setting(key):
    config = ensure_config_module_loaded().APP_CONFIG.get("t3_code", {})
    return config.get(key, "").strip()


_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def is_local_network_host(hostname):
    """Plain HTTP is allowed only for localhost and private/LAN IP literals (incl. Tailscale 100.64/10)."""
    if hostname == "localhost":
        return True
    try:
        address = ipaddress.ip_address(hostname or "")
    except ValueError:
        return False
    return (
        address.is_loopback or address.is_private or address.is_link_local
        or (address.version == 4 and address in _CGNAT_NETWORK)
    )


def mcp_url():
    url = setting("mcp_url").rstrip("/")
    parsed = urlsplit(url)
    secure = parsed.scheme == "https" or (
        parsed.scheme == "http" and is_local_network_host(parsed.hostname)
    )
    if (
        not secure or not parsed.hostname or not parsed.path.endswith("/mcp")
        or parsed.username is not None or parsed.query or parsed.fragment
    ):
        raise T3CodeError("t3_code.mcp_url must be an HTTPS /mcp URL, or an HTTP /mcp URL on localhost or a LAN IP")
    return url


RUNTIME_MODES = ("approval-required", "auto-accept-edits", "auto", "full-access")
DEFAULT_RUNTIME_MODE = "approval-required"


def runtime_mode():
    """Permission mode for threads the bridge creates; T3 caps it at the authorized level."""
    mode = setting("runtime_mode") or DEFAULT_RUNTIME_MODE
    if mode not in RUNTIME_MODES:
        raise T3CodeError(f"t3_code.runtime_mode must be one of: {', '.join(RUNTIME_MODES)}")
    return mode


def token_path():
    return Path(setting("auth_file") or "~/.config/open-xiaoai-bridge/t3-code.json").expanduser()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        try:
            json.dump(data, temporary)
            temporary.close()
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)


@asynccontextmanager
async def connect(url, *, auth=None, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    rejected = False

    async def watch_status(response):
        nonlocal rejected
        # During login a 401 is the normal start of the OAuth flow
        if token and response.status_code in (401, 403):
            rejected = True

    try:
        async with httpx.AsyncClient(
            auth=auth, headers=headers, timeout=30, follow_redirects=False,
            event_hooks={"response": [watch_status]},
        ) as http:
            async with streamable_http_client(url, http_client=http) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
    except Exception as exc:
        # The MCP client reports a rejected token as a generic error
        if rejected:
            raise T3AuthError("T3 Code rejected the token (expired or revoked)") from exc
        raise


async def call_tool(session, name, arguments):
    result = await session.call_tool(name, arguments)
    data = result.structuredContent
    if data is None and len(result.content) == 1 and result.content[0].type == "text":
        try:
            data = json.loads(result.content[0].text)
        except ValueError:
            pass
    if result.isError or not isinstance(data, dict) or data.get("error"):
        raise T3CodeError(f"{name} failed")
    return data


async def submit_voice_turn(session, arguments, *, url, fixed_thread_id, project_id):
    thread_id = fixed_thread_id
    if not thread_id:
        worktree_base = setting("worktree_base")
        mode = runtime_mode()
        auth_file = token_path()
        state_file = auth_file.with_name(f"{auth_file.name}.threads.json")
        # A thread keeps its permission mode, so a new mode needs its own thread.
        # The default mode keeps the original key so existing thread records stay valid.
        parts = [url, project_id, worktree_base]
        if mode != DEFAULT_RUNTIME_MODE:
            parts.append(mode)
        key = json.dumps(parts)
        # Concurrent commands in the bridge must share the first successfully created thread.
        async with _thread_creation_lock:
            try:
                threads = json.loads(state_file.read_text(encoding="utf-8"))
            except FileNotFoundError:
                threads = {}
            thread_id = threads.get(key)
            if not thread_id:
                launch = dict(arguments, projectId=project_id, title="小爱语音任务", runtimeMode=mode)
                if worktree_base:
                    launch["workspaceStrategy"] = {"type": "worktree", "baseRef": worktree_base}
                submitted = await call_tool(session, "t3_thread_launch", launch)
                thread_id, run_id = submitted.get("threadId"), submitted.get("runId")
                if not thread_id or not run_id:
                    raise T3CodeError("T3 Code did not return a run")
                threads[key] = thread_id
                write_json(state_file, threads)
                return thread_id, run_id

    # A new voice command replaces the running task. T3 Code queues mode="restart" whenever
    # an output schema is requested, so interrupt first (no effect on an idle thread).
    await call_tool(session, "t3_thread_interrupt", {"threadId": thread_id})
    submitted = await call_tool(session, "t3_thread_send", dict(arguments, threadId=thread_id, mode="queue"))
    if submitted.get("threadId") != thread_id:
        raise T3CodeError("T3 Code returned a different thread")
    run_id = submitted.get("runId")
    if not run_id:
        raise T3CodeError("T3 Code did not return a run")
    return thread_id, run_id


_REQUIRED_TOOLS = {"t3_thread_launch", "t3_thread_send", "t3_thread_wait", "t3_thread_interrupt"}


def load_credentials(url):
    try:
        credentials = json.loads(token_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise T3AuthError("Authorize this T3 Code endpoint first") from None
    token = credentials.get("access_token")
    if credentials.get("url") != url or not isinstance(token, str) or not token:
        raise T3AuthError("Authorize this T3 Code endpoint first")
    return credentials


def load_token(url):
    return load_credentials(url)["access_token"]


EXPIRY_NOTICE_SECONDS = 3 * 86400
_last_expiry_notice = None


def seconds_until_expiry():
    """Remaining lifetime of the saved token, or None when it is unknown."""
    credentials = load_credentials(mcp_url())
    expires_at = credentials.get("expires_at")
    if expires_at is None:
        # Files saved before expires_at existed: T3 Code tokens start with base64url
        # JSON claims, "exp" in milliseconds. Not a public format, so failure is fine.
        try:
            payload = credentials["access_token"].split(".")[0]
            claims = json.loads(urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            expires_at = claims["exp"] / 1000
        except (ValueError, KeyError, TypeError):
            return None
    return expires_at - time.time()


def expiry_notice():
    """Spoken reminder shortly before the token expires, at most once a day."""
    global _last_expiry_notice
    remaining = seconds_until_expiry()
    if remaining is None or not 0 < remaining <= EXPIRY_NOTICE_SECONDS:
        return ""
    now = time.monotonic()
    if _last_expiry_notice is not None and now - _last_expiry_notice < 86400:
        return ""
    _last_expiry_notice = now
    days = int(remaining // 86400)
    left = f"还有{days}天到期" if days else "将在一天内到期"
    return f"另外，{display_name()}的授权{left}，请重新授权。"


def auth_failure_reply():
    return f"{display_name()}的授权无效或已过期，请重新授权。"


def require_target():
    if not setting("thread_id") and not setting("project_id"):
        raise T3CodeError("t3_code.project_id or t3_code.thread_id is required")


async def check_connection(*, timeout=15):
    """Validate config and credentials, and confirm the endpoint exposes thread tools.

    Returns the endpoint origin (no path) for logging.
    """
    url = mcp_url()
    require_target()
    runtime_mode()
    token = load_token(url)
    async with asyncio.timeout(timeout):
        async with connect(url, token=token) as session:
            tools = {tool.name for tool in (await session.list_tools()).tools}
    if not _REQUIRED_TOOLS <= tools:
        raise T3CodeError("The MCP connection lacks thread launch, send, or wait access")
    parsed = urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}"


async def run_voice_task(prompt, on_accepted=None, *, timeout=300):
    """Run one voice command; returns None when a newer command interrupted it."""
    global _latest_command
    url = mcp_url()
    fixed_thread_id = setting("thread_id")
    project_id = setting("project_id")
    require_target()
    runtime_mode()
    token = load_token(url)
    suffix = rule_prompt()

    arguments = {
        "clientRequestId": str(uuid4()),
        "message": f"{prompt}\n\n{suffix}" if suffix else prompt,
        "outputSchema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
            "additionalProperties": False,
        },
    }
    async with asyncio.timeout(timeout):
        async with connect(url, token=token) as session:
            _latest_command += 1
            command = _latest_command
            thread_id, run_id = await submit_voice_turn(
                session, arguments, url=url, fixed_thread_id=fixed_thread_id, project_id=project_id,
            )
            if on_accepted is not None:
                await on_accepted()

            while True:
                result = await call_tool(session, "t3_thread_wait", {
                    "threadId": thread_id,
                    "runId": run_id,
                    "timeoutMs": 15000,
                })
                if result.get("runId") != run_id:
                    raise T3CodeError("T3 Code returned a different run")
                status = result.get("status")
                if status == "waiting" or result.get("pendingQuestionRequestIds"):
                    return f"{display_name()}正在等待你确认或补充信息，请打开任务线程。"
                if status == "completed":
                    output = result.get("output")
                    summary = output.get("summary") if isinstance(output, dict) else None
                    if isinstance(summary, str) and summary.strip():
                        return summary.strip()[:300] + expiry_notice()
                    return f"{display_name()}任务已完成，请打开任务线程查看结果。" + expiry_notice()
                if status == "interrupted" and command != _latest_command:
                    return None
                if not result.get("timedOut"):
                    return f"{display_name()}任务未完成，请打开任务线程查看状态。"
                await asyncio.sleep(1)


class LoginStorage(TokenStorage):
    """Keep the OAuth exchange in memory until the server connection is verified."""

    tokens = None
    client_info = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.client_info

    async def set_client_info(self, client_info):
        self.client_info = client_info


async def login():
    url = mcp_url()
    redirect_uri = "http://127.0.0.1:8765/callback"
    storage = LoginStorage()

    async def show_url(authorization_url):
        print(f"在浏览器中打开并授权：\n{authorization_url}", flush=True)

    async def read_callback():
        callback = await asyncio.to_thread(getpass, "授权后粘贴浏览器地址栏中的完整回调 URL：")
        target = urlsplit(callback.strip())
        if target._replace(query="", fragment="").geturl() != redirect_uri:
            raise T3CodeError("Unexpected OAuth callback URL")
        params = parse_qs(target.query)
        if not params.get("code") or not params.get("state"):
            raise T3CodeError("OAuth authorization was not granted")
        return params["code"][0], params["state"][0]

    auth = OAuthClientProvider(
        server_url=url,
        client_metadata=OAuthClientMetadata(
            client_name="Open-XiaoAI Bridge",
            redirect_uris=[AnyUrl(redirect_uri)],
            grant_types=["authorization_code"],
            response_types=["code"],
            token_endpoint_auth_method="none",
        ),
        storage=storage,
        redirect_handler=show_url,
        callback_handler=read_callback,
        timeout=300,
    )
    async with connect(url, auth=auth) as session:
        tools = {tool.name for tool in (await session.list_tools()).tools}
        if not _REQUIRED_TOOLS <= tools:
            raise T3CodeError("The MCP connection lacks thread launch, send, or wait access")
        projects = []
        cursor = None
        while True:
            page = await call_tool(session, "t3_project_list", {} if cursor is None else {"cursor": cursor})
            projects.extend(page["projects"])
            cursor = page.get("nextCursor")
            if cursor is None:
                break

    if storage.tokens is None:
        raise T3CodeError("T3 Code did not issue an OAuth token")
    path = token_path()
    credentials = {"url": url, "access_token": storage.tokens.access_token}
    if storage.tokens.expires_in is not None:
        credentials["expires_at"] = int(time.time()) + storage.tokens.expires_in
    write_json(path, credentials)
    print(f"授权已保存到 {path}。以下是 T3 Code 项目，可将对应 ID 填入 t3_code.project_id。")
    for project in projects:
        print(f"{project.get('id')}\t{project.get('name') or project.get('title') or ''}")


if __name__ == "__main__":
    try:
        asyncio.run(login())
    except T3CodeError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"T3 Code 授权失败（{type(exc).__name__}），请检查远端地址和授权。") from None
