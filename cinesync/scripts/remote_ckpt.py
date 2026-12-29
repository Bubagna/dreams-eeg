"""List tensors of a remote torch zip checkpoint, and fetch single tensors, using HTTP range requests. No code from the pickle is executed."""
import io, pickle, sys, urllib.request, zipfile, collections
import numpy as np

class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size, self.real = int(r.headers["Content-Length"]), r.url
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        rq = urllib.request.Request(self.real, headers={"Range": f"bytes={self.pos}-{self.pos+n-1}"})
        d = urllib.request.urlopen(rq).read(); b[:len(d)] = d; self.pos += len(d)
        return len(d)

T = collections.namedtuple("T", "dtype key offset shape stride")
class Storage:
    def __init__(self, n): self.n = n
class Stub:
    def __init__(self, *a, **k): self.a = a
    def __setstate__(self, s): self.s = s
    def __call__(self, *a, **k): return Stub(*a)
SEEN = set()
class U(pickle.Unpickler):
    def find_class(self, m, n):
        SEEN.add(f"{m}.{n}")
        if (m, n) == ("collections", "OrderedDict"): return collections.OrderedDict
        if n == "_rebuild_tensor_v2": return lambda st, off, sh, sd, *a: T(st[0], st[1], off, sh, sd)
        if n == "_rebuild_parameter": return lambda t, *a: t
        if n.endswith("Storage"): return Storage(n)
        return Stub
    def persistent_load(self, p): return (p[1].n, p[2])

def open_ckpt(url):
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(url), 1 << 20))
    pk = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    return z, pk[:-len("data.pkl")], U(io.BytesIO(z.read(pk))).load()

def fetch(z, root, t):
    # storages are stored uncompressed and shared by many tensors: read only the needed bytes
    n = int(np.prod(t.shape)) if t.shape else 1
    size = {"BFloat16Storage": 2, "HalfStorage": 2, "FloatStorage": 4}[t.dtype]
    info = z.getinfo(f"{root}data/{t.key}"); assert info.compress_type == 0
    f = z.fp.raw; f.seek(info.header_offset); h = f.read(30)
    f.seek(info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little") + t.offset * size)
    raw = f.read(n * size); assert len(raw) == n * size
    if t.dtype == "BFloat16Storage":
        a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        a = np.frombuffer(raw, {"FloatStorage": np.float32, "HalfStorage": np.float16}[t.dtype])
    return a.reshape(t.shape)

if __name__ == "__main__":
    for s in sys.argv[1:]:
        z, root, d = open_ckpt(f"https://huggingface.co/Fudan-fMRI/CineSync/resolve/main/subject-{s}/1/mp_rank_00_model_states.pt")
        print(s, "top-level keys", {k: type(v).__name__ for k, v in d.items()}); print("classes", SEEN)
        m = d["module"]; g = collections.defaultdict(lambda: [0, 0, set()])
        for k, v in m.items():
            p = ".".join(k.split(".")[:4]); n = int(np.prod(v.shape)); g[p][0] += 1; g[p][1] += n; g[p][2].add(v.dtype)
        for p, v in g.items(): print(f"  {p:70s} {v[0]:5d} {v[1]/1e6:10.2f}M {v[2]}")
        E = "conditioner.embedders.0.eeg_encoder."; F = "conditioner.embedders.0.fmri_encoder."
        for k in [E+"input_proj.weight", E+"input_proj.bias", E+"pos_embed", E+"cls_token", F+"channel_proj.weight", F+"channel_proj.bias", F+"pos_embed"] + [k for k in m if "logit_scale" in k and "embedders" in k]:
            a = fetch(z, root, m[k]); print(f"  {k} {a.shape} mean {a.mean():.4g} std {a.std():.4g} absmax {np.abs(a).max():.4g}")
