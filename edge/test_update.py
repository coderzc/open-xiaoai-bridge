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


def check_boot(root):
    script = Path(__file__).with_name("install.sh").read_text()
    definitions = script.split('[ "$(id -u)"', 1)[0].replace("/data/", f"{root}/")
    helpers = definitions + """
pidof() { :; }
stop() { :; }
sync() { :; }
previous=old
tmp=$PWD
"""

    def run(command):
        return subprocess.check_output(["sh", "-c", helpers + command], cwd=root, text=True)

    directory = root / "xiaoai-bridge-edge"
    directory.mkdir()
    binary = directory / "xiaoai-bridge-edge"
    start = directory / "start.sh"
    template = Path(__file__).with_name("start.sh").read_text()
    assert subprocess.check_output([BINARY, "--version", "--start-script"], text=True) == template
    (root / "template").write_text(template.replace("/data/", f"{root}/"))
    stub = f"""#!/bin/sh
if [ "$1" = --version ]; then
    cat {root}/template
else
    touch started
fi
"""
    binary.write_text(stub)
    binary.chmod(0o700)
    boot = root / "init.sh"
    backup = directory / "init.client"
    client = "#!/bin/sh\nexit 0\n"
    boot.write_text(client)
    run("previous=; install_boot")
    assert backup.read_text() == client
    current = boot.read_text()
    assert str(start) in current and "--aec-worker" not in current
    assert "--aec-worker" in start.read_text() and boot.stat().st_mode & 0o777 == 0o700
    before = boot.stat()
    run("install_boot")
    assert boot.stat().st_ino == before.st_ino and boot.stat().st_mtime_ns == before.st_mtime_ns
    run('inline_boot_script >"$BOOT"; install_boot')
    assert boot.read_text() == current
    run('legacy_boot_script >"$BOOT"; install_boot')
    assert boot.read_text() == current
    boot.unlink()
    run("install_boot")
    assert boot.read_text() == current

    custom = current + f"touch {root}/unexpected\n"
    boot.write_text(custom)
    (root / "template").write_text(start.read_text() + "# updated\n")
    run("install_boot; start_bridge; wait")
    assert boot.read_text() == custom and backup.read_text() == client
    assert (directory / "started").exists() and not (root / "unexpected").exists()
    assert start.read_text().endswith("# updated\n")
    (directory / "started").unlink()
    run('sh "$BOOT"')
    for _ in range(100):
        if (directory / "started").exists():
            break
        time.sleep(0.01)
    assert (directory / "started").exists() and (root / "unexpected").exists()
    run("uninstall")
    assert not start.exists()
    binary.write_text(stub)
    binary.chmod(0o700)
    run("previous=; install_boot")
    assert boot.read_text() == custom
    boot.unlink()
    boot.symlink_to(backup)
    run("install_boot; uninstall")
    assert boot.is_symlink() and backup.read_text() == client
    boot.unlink()
    binary.write_text("#!/bin/sh\necho old-version\n")
    binary.chmod(0o700)
    boot.write_text(client)
    run("install_boot")
    assert "--aec-worker" in start.read_text()
    assert boot.read_text() == client
    boot.write_text(current)
    run("uninstall; wait")
    assert boot.read_text() == client


with tempfile.TemporaryDirectory() as tmp:
    check_boot(Path(tmp).resolve())
print("Installer startup script checks OK")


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


def check_installer(root):
    # Run the installer's actual checks against a small fake /proc tree.
    script = Path(__file__).with_name("install.sh").read_text()
    definitions, _ = script.split('[ "$(id -u)"', 1)
    helpers = definitions.replace("/proc/", "./proc/")
    assert "healthy() {" in helpers and "stop_for_install() {" in helpers
    helpers += """
BIN=$(pwd -P)/installed
pidof() { echo 42; }
curl() { echo 200; }
sleep() { :; }
stop() { :; }
"""

    def run(command, ok):
        result = subprocess.run(["sh", "-c", helpers + command], cwd=root,
                                capture_output=True, text=True)
        assert result.returncode == (0 if ok else 1), (command, result.stderr)
        return result.stderr

    tcp = root / "proc/net/tcp"
    tcp.parent.mkdir(parents=True)
    proc = root / "proc/42"
    (proc / "fd").mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"xiaoai-bridge-edge\0")
    (proc / "fd/3").symlink_to("socket:[123]")
    exe = proc / "exe"
    exe.symlink_to(root / "temporary")
    (root / "installed").write_bytes(b"local build")
    (root / "candidate").write_bytes(b"new build")
    tcp.write_text("0: 0100007F:2385 00000000:0000 0A 0:0 0:0 0 0 0 123\n")
    assert "9093" in run("check_listener", False)
    run("healthy candidate", False)
    exe.unlink()
    exe.symlink_to(root / "installed")
    run("check_listener", True)
    assert "未释放" in run("stop_for_install", False)
    run("healthy candidate", False)
    run("healthy installed", True)
    run("curl() { echo 401; }; healthy installed", True)
    run("curl() { echo 500; }; healthy installed", False)
    run("curl() { echo 200; return 28; }; healthy installed", False)
    (proc / "fd/3").unlink()
    (proc / "fd/3").symlink_to("socket:[456]")
    run("healthy installed", False)
    (proc / "fd/3").unlink()
    (proc / "fd/3").symlink_to("socket:[123]")
    (proc / "cmdline").write_bytes(b"xiaoai-bridge-edge\0--aec-worker\0")
    run("healthy installed", False)
    tcp.write_text("0: 0100007F:2385 00000000:0000 06 0:0 0:0 0 0 0 0\n")
    run("stop_for_install", True)


with tempfile.TemporaryDirectory() as tmp:
    check_installer(Path(tmp).resolve())
print("Installer listener ownership and running binary checks OK")
