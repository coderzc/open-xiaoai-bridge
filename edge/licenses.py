"""Collect license texts of everything linked into the ARM binary."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = "armv7-unknown-linux-musleabihf"
data = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", TARGET], cwd=ROOT))
nodes = {n["id"]: n for n in data["resolve"]["nodes"]}
seen, queue = set(), [data["resolve"]["root"]]
while queue:
    item = queue.pop()
    if item not in seen:
        seen.add(item)
        # Build scripts and tests are not part of the binary.
        queue += [d["pkg"] for d in nodes[item]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]


def texts(folder):
    names = ("license", "licence", "copying", "notice", "copyright")
    files = [p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith(names)]
    return "\n\n".join(p.read_text(errors="replace").strip() for p in sorted(files))


out = [(ROOT / "THIRD_PARTY.md").read_text()]
missing = []
for p in sorted((p for p in data["packages"] if p["id"] in seen), key=lambda p: p["name"]):
    if p["id"] == data["resolve"]["root"]:
        continue
    folder = Path(p["manifest_path"]).parent
    body = texts(folder)
    if p["name"] == "rquickjs-sys":
        body += "\n\nQuickJS-NG\n\n" + texts(folder / "quickjs")
    if not body:
        missing.append(p["name"])
        body = "Authors: " + (", ".join(p["authors"]) or p["repository"] or "")
    out.append(f'{"=" * 78}\n{p["name"]} {p["version"]}\nLicense: {p["license"]}\n{p["repository"]}\n\n{body}')
for name in ("codemirror", "js-beautify"):
    folder = ROOT / "editor/node_modules" / name
    if not folder.exists():
        sys.exit("Run npm ci in editor/ first")
    out.append(f'{"=" * 78}\n{name}\n\n{texts(folder)}')
Path(sys.argv[1]).write_text("\n\n".join(out) + "\n")
print(f"{len(seen) - 1} crates, no license file in: {', '.join(missing) or 'none'}")
