"""Create an opt-in LAN configuration using OpenSSL 3. Run outside the repo."""
import base64
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

ip = ipaddress.IPv4Address(sys.argv[1])
if not ip.is_private or ip.is_loopback:
    raise ValueError("Expected the speaker's LAN IPv4 address")
os.umask(0o077)
if any(Path(name).exists() for name in ("lan.json", "access.txt", "speaker.pem")):
    raise FileExistsError("Use an empty directory to avoid replacing credentials")


def encode(data):
    return base64.b64encode(data).decode("ascii")


with tempfile.TemporaryDirectory() as tmp:
    key = Path(tmp) / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
                    "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", key,
                    "-subj", "/CN=XiaoAI Bridge Edge", "-addext", f"subjectAltName=IP:{ip}",
                    "-addext", "basicConstraints=critical,CA:FALSE", "-addext",
                    "extendedKeyUsage=serverAuth", "-days", "365", "-out", "speaker.pem"], check=True)
    cert = subprocess.check_output(["openssl", "x509", "-in", "speaker.pem", "-outform", "DER"])
    private = subprocess.check_output(["openssl", "pkcs8", "-topk8", "-nocrypt", "-in", key, "-outform", "DER"])
password = secrets.token_urlsafe(24)
header = "Basic " + encode(f"admin:{password}".encode())
config = dict(ip=str(ip), cert=encode(cert), key=encode(private),
              auth_sha256=encode(hashlib.sha256(header.encode()).digest()))
Path("lan.json").write_text(json.dumps(config))
Path("access.txt").write_text(f"https://{ip}:9443/\nadmin\n{password}\n\nSHA-256 {hashlib.sha256(cert).hexdigest()}\n")
