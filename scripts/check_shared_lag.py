"""H3: do subjects 1 and 2 share, episode by episode, a lag at which their EEG follows the audio?

Each subject's own season 9 decoder is applied to every training episode. The normalised curves of the two subjects are
added. Season 9 is the control. The noise level is the largest value found with the videos of other episodes.
"""
import os

src = open("scripts/check_raw_audio.py").read().split('k = np.arange(-15 * FS')[0]
curves = {}
for subj in ("sub01", "sub02"):
    os.environ["SUBJ"] = subj
    ns = {}
    exec(src, ns)
    curves[subj] = {e: ns["decode"](e, ns["fit"]([f for f in ns["S9"] if f != e], ns["S0"])) for e in ns["S7"] + ns["S9"]}
import numpy as np

FS, T, videos = ns["FS"], ns["T"], ns["videos"]
k = np.arange(T)
k = np.where(k < T // 2, k, k - T)
near = np.abs(k) <= 15 * FS
wrong, wrong_near = [], []
print("episode | sub-1 + sub-2, own video within 15 s: z, lag; each subject's z there | over all lags: z, lag")
rows = []
for e in range(18):
    c = (curves["sub01"][e] + curves["sub02"][e]) / np.sqrt(2)
    own = c[videos.index(e)]
    o = np.delete(c, videos.index(e), 0)
    wrong.append(o.max(1)); wrong_near.append(o[:, near].max(1))
    j = np.where(near, own, -9).argmax()
    a = own.argmax()
    rows.append((own[j], k[j] / FS))
    print(f"{ns['EPISODES'][e]} | z {own[j]:.1f} at {k[j] / FS:+.2f} s; {curves['sub01'][e][videos.index(e)][j]:.1f} and {curves['sub02'][e][videos.index(e)][j]:.1f} | z {own[a]:.1f} at {k[a] / FS:+.2f} s")
wn, wa = np.concatenate(wrong_near), np.concatenate(wrong)
print(f"noise, wrong videos: within 15 s median {np.median(wn):.1f}, 95th {np.percentile(wn, 95):.1f}, 99th {np.percentile(wn, 99):.1f}, max {wn.max():.1f}; all lags median {np.median(wa):.1f}, 95th {np.percentile(wa, 95):.1f}, max {wa.max():.1f} ({len(wa)} pairs)")
