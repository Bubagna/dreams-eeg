"""Is the fMRI tar of sub-0001 the same data as the one of sub-0005? Compare random volumes read by HTTP range with the local stack."""
import io, sys, tarfile, urllib.request
import numpy as np
U = "https://huggingface.co/datasets/Fudan-fMRI/CineBrain/resolve/main/sub-0005/fMRI_preprocessed_data.tar"
real = urllib.request.urlopen(urllib.request.Request(U, method="HEAD")).url
def rd(o, n): return urllib.request.urlopen(urllib.request.Request(real, headers={"Range": f"bytes={o}-{o+n-1}"})).read()
loc = np.load(sys.argv[1], mmap_mode="r"); rng = np.random.default_rng(0); M = 152576; same = []; idx = []
head = rd(0, 1 << 20); print("first headers at", [i for i in range(0, 1 << 20, 512) if head[i + 257:i + 262] == b"ustar"][:4])
for k in rng.integers(0, 26900, 80):
    b = rd(int(k) * M, 2 * M + 4096)
    o = next(i for i in range(0, len(b) - 512, 512) if b[i + 257:i + 262] == b"ustar" and b[i:i + 100].split(b"\0")[0].endswith(b".npy"))
    h = tarfile.TarInfo.frombuf(b[o:o + 512], "utf-8", "strict")
    x = np.load(io.BytesIO(b[o + 512:o + 512 + h.size]), allow_pickle=False); i = int(h.name.split("/")[-1][:-4])
    idx.append(i); same.append(np.array_equal(x.astype(np.float32), loc[i]))
print(f"identical volumes {sum(same)}/{len(same)}; in the test episodes (>=24300): {sum(s for s, i in zip(same, idx) if i >= 24300)}/{sum(i >= 24300 for i in idx)}")
