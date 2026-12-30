"""EEG and behaviour files of sub-0001 at the fixed commit, checked against the published size and sha256."""
import hashlib

from huggingface_hub import HfApi, hf_hub_download

from paths import DATA, REPO, REV

DATA.mkdir(exist_ok=True)
api = HfApi()
todo = []
for folder in ("processed/EEG/sub-0001", "rawdata/behavior/sub-0001"):
    todo += [f for f in api.list_repo_tree(REPO, folder, revision=REV, repo_type="dataset")]
total = sum(f.size for f in todo)
assert total < 6e9, total
print("files", len(todo), "bytes", total, flush=True)
hf_hub_download(REPO, "README.md", revision=REV, repo_type="dataset", local_dir=DATA)
for f in sorted(todo, key=lambda f: f.path):
    p = hf_hub_download(REPO, f.path, revision=REV, repo_type="dataset", local_dir=DATA)
    b = open(p, "rb").read()
    ok = len(b) == f.size
    if f.lfs:
        ok &= hashlib.sha256(b).hexdigest() == f.lfs.sha256
    else:
        ok &= hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == f.blob_id
    print(f.path, f.size, "OK" if ok else "MISMATCH", flush=True)
    assert ok, f.path
