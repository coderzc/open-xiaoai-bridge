"""Pack the pinned FunASR base model without executing pickle data."""
import hashlib
import struct
import zipfile
from tempfile import NamedTemporaryFile
from pathlib import Path

for name, digest in {
    "base.pt": "d30ed4bd0da3b94ebd2f4859aff245bac8d2d320012044570d79d1b95cda5119",
    "cmvn": "0555549dd2df36a0d36ca1057b54e5f16d355a574903a0151cfdce59b9df0578",
    "tokens2599": "33db42b824dbef866953e6c123293da316872d1fc06e04bc8fdced47d26d8a08",
}.items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected {name} revision")

widths = [400, 0, 140, 0] + [250, 0, 0, 128, 0] * 4 + [250, 0, 140, 0]
with zipfile.ZipFile("base.pt") as z, NamedTemporaryFile(dir=".", delete=False) as out:
    for i in (4, 6):
        values = Path("cmvn").read_text().splitlines()[i].split("[")[1].split("]")[0]
        out.write(struct.pack("<400f", *map(float, values.split())))
    for i, width in enumerate(widths):
        data = z.read(f"init/data/{i}")
        if not width:
            out.write(data)
            continue
        for row in struct.iter_unpack(f"<{width}f", data):
            scale = max(map(abs, row)) / 127 or 1.0
            out.write(struct.pack(f"<f{width}b", scale, *(round(x / scale) for x in row)))

Path(out.name).replace("fsmn.bin")
