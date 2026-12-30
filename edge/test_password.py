"""Change the web login of a built daemon and check it applies at once."""
import base64
import hashlib
import ipaddress
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

BINARY = Path(__file__).resolve().parent / "target/debug/xiaoai-bridge-edge"
API = "http://127.0.0.1:9093/api/v1/admin/"


def header(user, password):
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def call(path, auth, body=None):
    request = Request(API + path, None if body is None else json.dumps(body).encode(),
                      {"Authorization": auth, "Content-Type": "application/json",
                       "Accept": "application/json"}, method="GET" if body is None else "PUT")
    try:
        with urlopen(request, timeout=5) as response:
            return response.status
    except HTTPError as error:
        return error.code


def start(root):
    proc = subprocess.Popen([BINARY], cwd=root, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        time.sleep(0.05)
        try:
            call("config", "")
            return proc
        except URLError:
            continue
    raise TimeoutError("Daemon did not start")


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    old = header("admin", "first-password")
    digest = base64.b64encode(hashlib.sha256(old.encode()).digest()).decode()
    lan = root / "lan.json"
    # The certificate is unused here: only the loopback listener is exercised.
    lan.write_text(json.dumps(dict(ip="192.168.255.254", cert="", key="", auth_sha256=digest)))
    lan.chmod(0o600)
    change = dict(current_username="admin", current_password="first-password",
                  username="owner", password="second-password")
    proc = start(root)
    try:
        assert call("password", old, dict(change, current_password="wrong-password")) == 422
        assert call("password", old, dict(change, password="short")) == 422
        assert call("password", old, dict(change, username="a:b")) == 422
        assert call("password", "", change) == 401
        assert call("password", old, change) == 204
        new = header("owner", "second-password")
        assert call("config", old) == 401 and call("config", new) == 200
        saved = json.loads(lan.read_text())
        assert saved["ip"] == "192.168.255.254" and saved["auth_sha256"] != digest
        assert lan.stat().st_mode & 0o777 == 0o600
    finally:
        proc.terminate()
        proc.wait()
    proc = start(root)
    try:
        assert call("config", header("owner", "second-password")) == 200
    finally:
        proc.terminate()
        proc.wait()
with tempfile.TemporaryDirectory() as tmp:
    # A new installation: the program creates the login, without a certificate.
    root = Path(tmp)
    for _ in range(2):
        user, password = subprocess.check_output([BINARY, "--new-login"], cwd=root, text=True).split()
        lan = root / "lan.json"
        assert user == "admin" and len(password) == 12 and password not in lan.read_text()
        assert lan.stat().st_mode & 0o777 == 0o600
    proc = start(root)
    try:
        assert call("config", header(user, "wrong-password")) == 401
        assert call("config", header(user, password)) == 200
        names = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        lan_nets = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
        ip = next((a[4][0] for a in names if any(ipaddress.ip_address(a[4][0]) in n for n in lan_nets)), None)
        if ip is None:
            print("No LAN address, skipped the LAN listener")
        else:
            def page(host, auth):
                request = Request(f"http://{ip}:9080/", headers={"Host": host})
                if auth:
                    request.add_header("Authorization", auth)
                try:
                    with build_opener(ProxyHandler({})).open(request, timeout=20) as response:
                        return response.status
                except HTTPError as error:
                    return error.code
            assert page(f"{ip}:9080", "") == 401
            assert page(f"{ip}:9080", header(user, password)) == 200
            assert page("example.org", header(user, password)) == 403
    finally:
        proc.terminate()
        proc.wait()
print("Password change OK")
