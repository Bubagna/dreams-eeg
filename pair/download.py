"""Download PAIR (Hugging Face skywalker-p/PAIR, tag v1.0.0) and verify every SHA-256 digest.

Parts are verified in memory and written directly into the final file, so parts never take disk space.
Usage: python -I download.py OUT_DIR
"""
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "cfd6133de026c3cc81be16c9492faeec5c13a8ad"  # target of tag v1.0.0
BASE = f"https://huggingface.co/datasets/skywalker-p/PAIR/resolve/{COMMIT}/"
SMALL = ["transport.json", "manifest.json", "README.md", "LICENSE", "recordings.csv"]
sha = lambda b: hashlib.sha256(b).hexdigest()


def get(rel):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(rel), timeout=90) as r:
                return r.read()
        except OSError as e:
            print("retry", rel, e, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {rel}")


def safe(rel):
    p = Path(rel)
    assert not p.is_absolute() and ".." not in p.parts, rel
    return out / p


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(entry):
    path = safe(entry["path"])
    if path.exists() and path.stat().st_size == entry["bytes"] and file_sha(path) == entry["sha256"]:
        return "present"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        for part in entry.get("parts") or [entry]:
            b = get(part["path"])
            assert len(b) == part["bytes"] and sha(b) == part["sha256"], part["path"]
            f.write(b)
    assert tmp.stat().st_size == entry["bytes"] and file_sha(tmp) == entry["sha256"], entry["path"]
    os.replace(tmp, path)
    return "downloaded"


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name in SMALL:
    (out / name).write_bytes(get(name))
entries = json.load(open(out / "transport.json"))["files"]
manifest = {e["path"]: e for e in json.load(open(out / "manifest.json"))["files"]}
assert all(manifest[e["path"]]["sha256"] == e["sha256"] for e in entries if e["path"] in manifest)
have = {e["path"] for e in entries}
entries += [e for p, e in manifest.items() if p not in have and p not in SMALL]
print(len(entries), "files", sum(e["bytes"] for e in entries) / 1e9, "GB", flush=True)
with ThreadPoolExecutor(4) as pool:
    r = list(pool.map(fetch, entries))
assert not set(manifest) - have - set(SMALL) - {e["path"] for e in entries}
print({k: r.count(k) for k in set(r)}, "all digests match")
