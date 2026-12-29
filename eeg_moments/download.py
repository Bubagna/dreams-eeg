"""Download the public CC0 derivatives of OpenNeuro ds008257 and check size and MD5 (the ETag of single-part uploads).

Usage: python -I download.py OUT_DIR PREFIX [PREFIX ...]     prefixes are relative to ds008257/derivatives/
"""
import hashlib
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET, ROOT = "https://s3.amazonaws.com/openneuro.org", "ds008257/derivatives/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def listing(prefix):
    token = None
    while True:
        q = {"list-type": "2", "prefix": ROOT + prefix}
        if token:
            q["continuation-token"] = token
        t = ET.fromstring(urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(q)}", timeout=60).read())
        for c in t.findall("s:Contents", NS):
            yield c.find("s:Key", NS).text, int(c.find("s:Size", NS).text), c.find("s:ETag", NS).text.strip('"')
        token = t.findtext("s:NextContinuationToken", None, NS)
        if not token:
            return


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(item):
    key, size, etag = item
    rel = Path(key[len(ROOT):])
    assert not rel.is_absolute() and ".." not in rel.parts
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        if path.exists() and path.stat().st_size == size and (("-" in etag) or md5(path) == etag):
            return f"{'size only' if '-' in etag else 'md5 ok'} {size} {rel}"
        try:
            with urllib.request.urlopen(f"{BUCKET}/{urllib.parse.quote(key)}", timeout=60) as r, open(path, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
        except OSError as e:
            print("retry", rel, e, flush=True)
    raise RuntimeError(f"failed {rel}")


out = Path(sys.argv[1])
items = [i for p in sys.argv[2:] for i in listing(p)]
print(len(items), "files", sum(i[1] for i in items) / 1e9, "GB", flush=True)
with ThreadPoolExecutor(4) as pool:
    lines = list(pool.map(fetch, items))
print(sum(l.startswith("md5 ok") for l in lines), "with md5 checked,", sum(l.startswith("size only") for l in lines), "with size only")
print("\n".join(l for l in lines if "ME_feats" not in l))
