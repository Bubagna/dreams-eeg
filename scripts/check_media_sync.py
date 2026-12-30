# WARNING (30 Dec 2026): the times of the pictures used here are wrong. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""H1 and H2: are the released audio clips in step with the released video clips, and are clips consecutive? No EEG here.

H1: cuts and title animations change picture and sound together, so frame change and audio spectral change correlate at lag 0.
H2: consecutive clips join smoothly; a repeated or missing piece shows up at the borders.
"""
import io
import tarfile

import av
import numpy as np

from common import SCRATCH

FS, SR = 25, 48000
HOP = SR // FS
n = 8100
spec = np.zeros((n, 4 * FS, 24), np.float32)
edge = np.zeros((n, 2, SR // 2), np.float32)
bands = np.unique(np.geomspace(2, HOP // 2, 25).astype(int))
win = np.hanning(HOP)
with tarfile.open(SCRATCH / "audio/audio_split.tar", "r|", bufsize=1 << 24) as tar:
    for m in tar:
        stem = m.name.split("/")[-1].split(".")[0]
        if not m.isfile() or not stem.isdigit():
            continue
        with av.open(io.BytesIO(tar.extractfile(m).read())) as c:
            x = np.concatenate([f.to_ndarray().mean(0) for f in c.decode(audio=0)])[: 4 * SR].astype(np.float32)
        i = int(stem)
        x = np.pad(x, (0, 4 * SR - len(x)))
        p = np.abs(np.fft.rfft(x.reshape(4 * FS, HOP) * win)) ** 2
        s = np.log(np.stack([p[:, a:b].mean(1) for a, b in zip(bands[:-1], bands[1:])], 1) + 1e-8)
        spec[i, :, : s.shape[1]] = s
        edge[i] = x[: SR // 2], x[-SR // 2:]
np.save(SCRATCH / "audio_logspec_25hz.npy", spec)

z = lambda v: (v - v.mean()) / v.std()
smooth = lambda v, k: np.convolve(v, np.ones(k) / k, "same")
S = spec.reshape(30, -1, 24)
g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r")
T = 270 * 4 * FS
t = np.arange(T) / FS
K = 15 * FS
lags = np.arange(-K, K + 1)
print("H1. lag (s) > 0: the sound comes after the picture")
C = []
for e in range(30):
    f = g[e * 270:(e + 1) * 270, :32].reshape(270 * 32, -1).astype(np.float32)
    d = np.abs(np.diff(f, axis=0, prepend=f[:1])).mean(1)
    v = np.interp(t, np.arange(len(d)) / 8, np.log1p(d))
    w = 12
    c = np.cumsum(np.vstack([np.zeros((w, 24)), S[e], np.zeros((w, 24))]), 0)
    a = np.zeros(T)
    a[w:-w] = np.abs((c[3 * w: T + w] - c[2 * w: T]) - (c[2 * w: T] - c[w: T - w])).mean(1)[: T - 2 * w] / w
    v, a = z(v - smooth(v, 10 * FS)), z(a - smooth(a, 10 * FS))
    r = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(v)), n=T)[lags % T] / T
    C.append(r)
C = np.array(C)
for e, r in enumerate(C):
    zc = (r - np.median(r)) / (1.4826 * np.median(np.abs(r - np.median(r))))
    print(f"  video {e:2d}: peak r {r.max():.3f} (z {zc.max():.1f}) at {lags[r.argmax()] / FS:+.2f} s; r at 0 s {r[K]:.3f}")
for name, a in (("season 7", 0), ("season 9", 10), ("season 11", 20)):
    m = C[a:a + 10].mean(0)
    print(f"  {name} mean: peak {m.max():.3f} at {lags[m.argmax()] / FS:+.2f} s, at 0 s {m[K]:.3f}")

print("H2. borders between consecutive clips")
b = np.arange(n - 1)
b = b[(b + 1) % 270 != 0]
rms = lambda x: np.sqrt((x ** 2).mean(-1) + 1e-12)
lv = 20 * np.log10(rms(edge[:, :, :]) + 1e-6)
short = 960
jump = np.abs(20 * np.log10(rms(edge[b, 1, -short:]) / rms(edge[b + 1, 0, :short])))
inside = np.abs(20 * np.log10(rms(edge[b, 1, -2 * short:-short]) / rms(edge[b, 1, -short:])))
step = np.abs(edge[b + 1, 0, 0] - edge[b, 1, -1])
norm = np.abs(np.diff(edge[b, 1, -short:], axis=-1)).mean(-1) + 1e-9
dup = []
for i in b:
    y, x = edge[i, 1], edge[i + 1, 0]
    q = x[2400:7200] - x[2400:7200].mean()
    N = 2 ** 16
    c = np.fft.irfft(np.fft.rfft(y, N) * np.conj(np.fft.rfft(q, N)), N)[: len(y) - len(q)]
    e2 = np.convolve(y ** 2, np.ones(len(q)), "valid")[: len(c)]
    dup.append((c / np.sqrt(e2 * (q ** 2).sum() + 1e-9)).max())
dup = np.array(dup)
G = lambda i, k: g[i, k].astype(np.float32)
vb = np.array([np.abs(G(i, 32) - G(i + 1, 0)).mean() for i in b])
vi = np.array([np.abs(G(i, 30) - G(i, 31)).mean() for i in b])
for name, lo in (("season 7", 0), ("season 9", 2700), ("season 11", 5400)):
    s = (b >= lo) & (b < lo + 2700)
    print(f"  {name}: level step at border {np.median(jump[s]):.2f} dB (inside {np.median(inside[s]):.2f}); sample step / typical step {np.median(step[s] / norm[s]):.2f}; "
          f"borders with repeated sound (r > 0.95) {(dup[s] > 0.95).mean():.3f}; picture: last frame vs next first {np.median(vb[s]):.2f} (inside step {np.median(vi[s]):.2f})")
