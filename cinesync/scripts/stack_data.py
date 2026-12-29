"""Stack the released 0.8 s segments of one modality into one float32 array (segment x ...), without any other processing."""
import io, sys, tarfile
import numpy as np
tar, out, kind = sys.argv[1:4]
N = 27000
shape = (N, 64, 800) if kind == "eeg" else (N, 18946)
a = np.lib.format.open_memmap(out + ".part.npy", mode="w+", dtype=np.float32, shape=shape)
seen = np.zeros(N, bool)
with tarfile.open(tar, "r|", bufsize=1 << 24) as t:
    for m in t:
        if not m.isfile() or not m.name.endswith(".npy"):
            continue
        i = int(m.name.split("/")[-1][:-4]); x = np.load(io.BytesIO(t.extractfile(m).read()), allow_pickle=False)
        a[i] = x[:64, :] if kind == "eeg" else x
        assert not seen[i]; seen[i] = True
a.flush()
print("segments", seen.sum(), "missing", np.where(~seen)[0][:20], "finite", np.isfinite(a[::50]).all())
import os; os.rename(out + ".part.npy", out)
