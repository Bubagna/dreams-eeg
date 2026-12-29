"""Match every EEG training episode against the cuts of every video episode at every lag, in case order or offset differ.

Test episodes (rows 18 and 19) are not read. Season 11 (videos 20-29) serves as a control: subject 1 never saw it.
"""
import av
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CLIPS, CLIPS_PER_EP, N_TRAIN_EP, SCRATCH, SEG_PER_EP

FS = 50
T = CLIPS_PER_EP * 4 * FS
bp = butter(2, [1, 12], "band", fs=FS, output="sos")


def load_eeg(e):
    raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")[e * SEG_PER_EP:(e + 1) * SEG_PER_EP]
    x = raw.transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    x = sosfiltfilt(bp, resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1), axis=1)
    x -= np.median(x, 0)
    s = 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return np.clip(x / s, -4, 4)


def gray(i):
    with av.open(str(CLIPS / f"{i:06d}.mp4")) as c:
        return np.stack([f.reformat(width=96, height=64, format="gray").to_ndarray() for f in c.decode(video=0)][:32])


def cut_train(frames):
    g = frames.reshape(CLIPS_PER_EP * 32, -1).astype(np.float32)
    d = np.abs(np.diff(g, axis=0, prepend=g[:1])).mean(-1)
    c = np.flatnonzero((d > 20) & (d >= np.roll(d, 1)) & (d > np.roll(d, -1)))
    c = np.round(c[np.r_[True, np.diff(c) > 4]] / 8 * FS).astype(int)
    imp = np.zeros(T)
    imp[c] = 1 / len(c)
    return imp


videos = list(range(18)) + list(range(20, 30))
g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r")
with ThreadPoolExecutor(8) as pool:
    s11 = np.stack(list(pool.map(gray, range(5400, 8100)))).reshape(10, CLIPS_PER_EP, 32, 64, 96)
imps = [cut_train(g[v * 270:(v + 1) * 270, :32]) for v in range(18)] + [cut_train(s) for s in s11]
fi = np.conj(np.fft.rfft(np.stack(imps)))


def scores(x):
    fx = np.fft.rfft(x)
    out = []
    for f in fi:
        a = np.fft.irfft(fx * f, n=T)
        p = np.convolve(np.r_[(a ** 2).mean(0), (a ** 2).mean(0)[:9]], np.ones(10) / 10, "valid")
        z = (p - np.median(p)) / (1.4826 * np.median(np.abs(p - np.median(p))))
        k = int(z.argmax())
        out.append((z[k], (k if k < T // 2 else k - T) / FS))
    return out


eeg = [load_eeg(e) for e in range(N_TRAIN_EP)]
print("eeg ep | own-video max z @ lag | best video, z, lag")
for e, x in enumerate(eeg):
    s = scores(x)
    b = max(range(len(s)), key=lambda i: s[i][0])
    print(f"{e:2d} | {s[e][0]:5.1f} @ {s[e][1]:+7.2f} | video {videos[b]:2d} z {s[b][0]:5.1f} @ {s[b][1]:+7.2f}")

print("positive control: a synthetic 0.3-sd response at +0.2 s added to episode 0")
kernel = np.sin(np.linspace(0, 2 * np.pi, 15))
resp = np.real(np.fft.irfft(np.fft.rfft((imps[0] > 0).astype(float)) * np.fft.rfft(np.r_[np.zeros(5), kernel, np.zeros(T - 20)]), n=T))
topo = np.random.default_rng(0).standard_normal((64, 1))
s = scores(eeg[0] + 0.3 * topo * resp)
print("   own video z %.1f @ %+.2f" % s[0], "| best other z %.1f" % max(v[0] for v in s[1:]))
