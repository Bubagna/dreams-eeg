"""Is there any audio tracking in the season 7 EEG, in any order? Uses the decoder fitted on season 9."""
import sys

sys.argv = ["", "0.3", "8", "0.1", "scratch/sub01_beh"]
exec(open("scripts/check_offsets.py").read().split("beh = {}")[0])

C = {}
for e in range(N_TRAIN_EP):
    p = z(decoder(e) @ lagged(X[e], 0))
    c = np.fft.irfft(np.fft.rfft(p) * fy, n=T, axis=-1) / T
    C[e] = c / c.std()
k = np.arange(-15 * FS, 15 * FS + 1)
for name, group in (("season 7", range(10)), ("season 9", range(10, 18))):
    pooled = np.sum([C[e][videos.index(e)][k % T] for e in group], 0) / np.sqrt(len(group))
    j = pooled.argmax()
    w = pooled[(k >= 60) & (k <= 100)].max()
    print(f"{name}: pooled own-video z max {pooled[j]:.1f} at {k[j] / FS:+.2f} s; max z between +1.2 and +2.0 s: {w:.1f}")
print("max z between +1.2 and +2.0 s for each EEG episode (rows) and video (columns)")
M = np.array([C[e][:, 60:101].max(1) for e in range(N_TRAIN_EP)])
print("       " + " ".join(f"{v:4d}" for v in videos))
for e in range(N_TRAIN_EP):
    print(f"ep {e:2d}: " + " ".join(f"{m:4.1f}" for m in M[e]), "| best", videos[M[e].argmax()])
raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")
print("ep: median channel sd uV | flat channels | segments over 150 uV | median |corr| between channels | median sd ratio of TR-locked mean")
for e in range(N_TRAIN_EP):
    r = np.asarray(raw[e * SEG_PER_EP:(e + 1) * SEG_PER_EP])
    c = r[:, :, ::20].transpose(1, 0, 2).reshape(64, -1)
    sd = c.std(1)
    cc = np.corrcoef(c[sd > 1e-3])
    print(f"{e:2d}: {np.median(sd):6.1f} | {(sd < 1e-3).sum()} | {(np.abs(r).max((1, 2)) > 150).mean():.2f} | {np.median(np.abs(cc)):.2f} | {np.median(r.mean(0).std(-1) / r.std((0, 2))):.3f}")
