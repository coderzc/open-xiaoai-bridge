"""Exercise the local API with fake audio commands and disposable credentials."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import json
import os
import subprocess
import time

BINARY = Path(__file__).resolve().parent / "target/debug/xiaoai-bridge-edge"


def request(path, token=None, body=None, method=None, expected=200, content="application/json"):
    headers = {"Content-Type": content}
    if token:
        headers["Authorization"] = "Bearer " + token
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    req = Request("http://127.0.0.1:9093/api/v1/" + path, body, headers, method=method)
    try:
        with urlopen(req, timeout=5) as r:
            assert expected == r.status, (path, r.status)
            return json.load(r)
    except HTTPError as e:
        assert e.code == expected, (path, e.code)


@contextmanager
def server(root, setup=False):
    args = [BINARY] + (["--local-admin"] if setup else [])
    proc = subprocess.Popen(args, cwd=root, env=dict(os.environ, PATH=str(root), TMPDIR=str(root)))
    try:
        for _ in range(100):
            assert proc.poll() is None
            try:
                request("user/status", expected=401)
                break
            except OSError:
                time.sleep(0.05)
        yield
    finally:
        proc.terminate()
        proc.wait(timeout=3)


def token(role, revision, admin=None, revoke=False):
    data = request("admin/tokens", admin, dict(role=role, revision=revision, revoke=revoke), "PUT")
    return data.get("token")


with TemporaryDirectory() as folder:
    root = Path(folder)
    for name in ["sh", "mphelper", "aplay", "miplayer", "ubus", "killall", "pidof"]:
        cmd = root / name
        cmd.write_text('#!/bin/sh\necho "$0 $*" >>calls\necho 0\n' if name != "ubus"
                       else '#!/bin/sh\necho "$0 $*" >>calls\necho \'{"code":0}\'\n')
        cmd.chmod(0o700)
    with server(root, True):
        admin = token("admin", 0)
        user = token("user", 1, admin)
        assert admin and user and user != admin
    store = root / "api-tokens.json"
    assert store.stat().st_mode & 0o777 == 0o600
    assert admin not in store.read_text() and user not in store.read_text()
    with server(root):
        request("admin/config", expected=401)
        request("user/health", "invalid", expected=401)
        for endpoint in ["config", "tokens", "variables", "status"]:
            request("admin/" + endpoint, user, expected=403)
        request("admin/script/test", user, {}, expected=403)
        request("admin/agents/openai/history", user, method="DELETE", expected=403)
        request("admin/tokens", user, {}, "PUT", 403)
        assert "token" not in request("admin/tokens", admin)
        assert request("admin/config", admin)["revision"] == 0
        assert request("user/status", admin)["data"]["status"] == "idle"
        assert request("user/health", user)["data"]["speaker_ready"]
        request("user/tts/voices?provider=doubao", user, expected=404)
        request("user/tts", user, {"text": "hello"}, expected=422)
        request("user/tts", user, {"provider":"doubao","text":"hello"}, expected=400)
        request("user/tts", user, {"provider":"mlx_audio","text":"hello"}, expected=400)
        request("user/tts", user, {"provider":"xiaoai","text":"hello","speaker":"abc"}, expected=400)
        for field in ("speaker", "voice", "speaker_id"):
            body = {"provider":"xiaoai","text":"hello","blocking":True,field:"default"}
            result = request("user/tts", user, body)
            assert result["provider"] == "xiaoai" and result["speaker"] == "default"
            assert "voice" not in result
        assert request("user/wakeup", user, {"silent": True})["success"]
        assert request("user/wakeup", user, method="POST")["success"]
        assert request("user/play/text", user, {"text": "hello", "blocking": True})["success"]
        assert request("user/play/url", user, {"url": "https://example.com/audio.mp3", "blocking": True})["success"]
        for suffix in ["mp3", "pcm", "wav"]:
            content = b"0" * 80000
            data = (b'--demo\r\nContent-Disposition: form-data; name="file"; filename="a.' +
                    suffix.encode() + b'"\r\n\r\n' + content + b'\r\n--demo--\r\n')
            result = request("user/play/file?blocking=true", user, data,
                             content="multipart/form-data; boundary=demo")
            assert result["size"] == len(content)
            assert not list(root.glob("edge-*." + suffix))
        assert request("user/interrupt", user, method="POST")["success"]
        replacement = token("user", 2, admin)
        request("user/status", user, expected=401)
        assert request("user/status", replacement)["success"]
        token("user", 3, admin, revoke=True)
        request("user/status", replacement, expected=401)
        assert request("admin/tokens", admin)["user"] is False
print("API roles, persistence, rotation, revocation, audio controls and upload OK")
