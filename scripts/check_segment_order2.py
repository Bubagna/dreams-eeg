"""Pattern of the wrong order found by check_segment_order.py: which segments have a successor, by parity, and where each 0.8 s segment of
sub-0002 lies in the raw recording. Read-only, no videos."""
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

h = Path.home() / "dreams"
sys_files = {"sub-0002 (season 9)": h / "scratch/eeg_1000hz_uv_sub02_s9.npy", "sub-0005": h / "cinesync/data/eeg_sub0005.npy"}


def step_ok(A, i, d):
    """Is segment i + d the continuation of segment i? Distance of the borders over the step inside."""
    x, y = np.asarray(A[i, :60]).astype(float), np.asarray(A[i + d, :60]).astype(float)
    return np.median(np.abs(y[:, 0] - 2 * x[:, -1] + x[:, -2])) / np.median(np.abs(np.diff(x[:, 400:480], axis=1))) < 1.0


for name, f in sys_files.items():
    A = np.load(f, mmap_mode="r")
    print("==", name)
    for e in range(0, len(A) // 1350, 3):
        s = "".join("1" if step_ok(A, i, 1) else "2" if step_ok(A, i, 2) else "3" if step_ok(A, i, 3) else "." for i in range(e * 1350 + 600, e * 1350 + 680))
        print(f"  episode {e}, segments 600-679, distance of the continuation (. = none within 3): {s}")
    i = np.arange(0, len(A) - 1353, 7)
    for p in (0, 1):
        j = i[(i % 1350) % 2 == p]
        print("  position in the episode", ("even", "odd")[p], {d: round(float(np.mean([step_ok(A, k, d) for k in j[:600]])), 2) for d in (1, 2, 3)}, flush=True)

FS, W = 200, 160


def locate(A, first, raw, segs):
    x = raw[:60] - raw[:60].mean(0)
    n = x.shape[1]
    N = 2 ** int(np.ceil(np.log2(n + W)))
    F = np.fft.rfft(x, N)
    c1, c2 = [np.cumsum(np.c_[np.zeros(60), v], 1) for v in (x, x ** 2)]
    e = ((c2[:, W:] - c2[:, :-W]) - (c1[:, W:] - c1[:, :-W]) ** 2 / W).sum(0)
    out = []
    for i in segs:
        p = np.asarray(A[first + i, :60]).astype(float)
        p = resample_poly(p - p.mean(1, keepdims=True), 1, 5, axis=1)
        p -= p.mean(0)
        p -= p.mean(1, keepdims=True)
        c = np.fft.irfft((F * np.conj(np.fft.rfft(p, N))).sum(0), N)[:len(e)] / np.sqrt(e * (p ** 2).sum() + 1e-9)
        k = int(c.argmax())
        out.append(f"{i}->{k / FS / 0.8:.2f}({c[k]:.2f})")
    return " ".join(out)


print("== segment number in the released file -> place in the raw recording of the same episode, in units of 0.8 s (correlation)")
A1 = np.load(h / "scratch/eeg_1000hz_uv.npy", mmap_mode="r")
print("control sub-0001 S09E03:", locate(A1, 12 * 1350, np.load(h / "scratch/raw200/sub01_3.npz")["aas"].astype(float), range(300, 306)))
A2 = np.load(sys_files["sub-0002 (season 9)"], mmap_mode="r")
for ep in (3, 5, 8):
    raw = np.load(h / f"scratch/raw200/sub02_{ep}.npz")["aas"].astype(float)
    for s in (0, 300, 900, 1330):
        print(f"sub-0002 S09E{ep:02d}:", locate(A2, (ep - 1) * 1350, raw, range(s, s + 12)), flush=True)
