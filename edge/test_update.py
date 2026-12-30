"""Check and start an update against fake release folders and a fake installer."""
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BINARY = Path(__file__).resolve().parent / "target/debug/xiaoai-bridge-edge"
API = "http://127.0.0.1:9093/api/v1/admin/update"
ASSET = "xiaoai-bridge-edge-armv7"


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def call(path="", body=None):
    request = Request(API + path, None if body is None else json.dumps(body).encode(),
                      {"Content-Type": "application/json", "Accept": "application/json"},
                      method="GET" if body is None else "POST")
    try:
        with urlopen(request, timeout=20) as response:
            text = response.read()
            return response.status, json.loads(text) if text else None
    except HTTPError as error:
        return error.code, None


def wait(state):
    for _ in range(100):
        data = call()[1]
        if data["state"] == state:
            return data
        time.sleep(0.1)
    raise AssertionError(data)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    releases = root / "releases"
    for source in ("github", "gitee"):
        (releases / source / "edge-main").mkdir(parents=True)

    def publish(source, checksum, version):
        folder = releases / source / "edge-main"
        (folder / f"{ASSET}.sha256").write_text(f"{checksum}  {ASSET}\n")
        (folder / f"{ASSET}.version").write_text(version + "\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=releases))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    installer = root / "installer.sh"
    env = dict(os.environ, GITHUB_URL=base + "/github", GITEE_URL=base + "/gitee",
               XIAOAI_UPDATE_DIR=tmp, XIAOAI_UPDATE_SCRIPT=str(installer), NO_PROXY="127.0.0.1")
    proc = subprocess.Popen([BINARY, "--local-admin"], cwd=root, env=env, stdin=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            time.sleep(0.05)
            try:
                status, data = call()
                break
            except URLError:
                pass
        assert status == 200 and data["state"] == "idle" and data["log"] == [], data
        version = data["version"]

        assert call("/check", {})[0] == 502  # neither source has a release
        own = hashlib.sha256(BINARY.read_bytes()).hexdigest()
        publish("gitee", own, "main@old 99999999999")
        # Only Gitee answers, so automatic falls back to it.
        assert call("/check", {})[1] == {"version": version, "latest": "main@old", "available": False,
                                             "older": False}
        publish("github", "0" * 64, "main@new 99999999999")
        assert call("/check", {})[1] == {"version": version, "latest": "main@new", "available": True, "older": False}
        # An older build, or one from before times were recorded, is not offered.
        for line in ("main@past 1000", "main@past"):
            publish("github", "0" * 64, line)
            data = call("/check", {})[1]
            assert data["older"] and not data["available"], data
        publish("github", "0" * 64, "main@new 99999999999")
        # GitHub decides what is current.
        assert call("/check", {"source": "auto"})[1] == {"version": version, "latest": "main@new", "available": True,
                                                     "older": False}
        assert call("/check", {"source": "gitee"})[1]["available"] is False
        assert call("/check", {"source": "elsewhere"})[0] == 422

        installer.write_text('echo "source=$SOURCE version=$VERSION force=$FORCE"\n'
                             'echo "  密码    secret"\nwhile [ ! -f release ]; do sleep 0.1; done\n')
        assert call("", {"source": "gitee"})[0] == 202
        data = wait("running")
        time.sleep(0.3)
        assert call()[1]["log"] == ["source=gitee version=main force=1"], call()[1]
        assert call("", {})[0] == 409
        (root / "release").touch()
        data = wait("done")
        assert data["log"] == ["source=gitee version=main force=1"], data

        installer.write_text("echo broken\nexit 3\n")
        assert call("", {})[0] == 202
        assert wait("failed")["log"] == ["broken"]
    finally:
        proc.terminate()
        proc.wait()
        server.shutdown()
print("Update check, start, progress and failure OK")
