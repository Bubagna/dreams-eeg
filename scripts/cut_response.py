"""EEG response to shot cuts, following cut_plan.py. Usage: cut_response.py RUN_DIR (RUN_DIR/plan.json must exist)"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from audio_lag200 import nominal
from common import CLIPS_PER_EP, SCRATCH, SEG_PER_EP
from cut_plan import PLAN
from raw_clean200 import SCALP, down, heartbeat_subtract, locked_share, rereference

FS, EP, SUBJ = 100, range(1, 9), ("sub01", "sub02")
CUT_L, AUD_L = np.arange(-20, 80), np.arange(-20, 60)
BASE = slice(0, 20)
WIN = slice(25, 55)  # 0.05-0.35 s in CUT_L
N_SHIFT, N_DRAW, MIN_SHIFT = 1500, 10000, 10 * FS
idx = lambda e_numbers: np.array(e_numbers) - 1
pos = np.array([p for c, p in mne.channels.make_standard_montage("GSN-HydroCel-64_1.0").get_positions()["ch_pos"].items() if c != "Cz"][:64]) * 1000
OCC, FRONT = idx(PLAN["occipital"]), idx(PLAN["frontal"])
bp = butter(4, [1, 20], "band", fs=FS, output="sos")
cuts = np.load(SCRATCH / "cuts_s9.npz")
env = np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, -1)[10:18].astype(float)
start_audio = json.load(open(SCRATCH / "raw200/start_times.json"))


def start(subj, e, source="file"):
    if source == "audio":
        return start_audio[subj]["start_from_audio"][str(e)]
    v = nominal(subj)[e]
    return v if abs(v - 1.8) < 0.5 else 1.80


def finish(x200):
    """200 Hz, average reference -> 100 Hz, 1-20 Hz, and the mask of usable samples."""
    y = sosfiltfilt(bp, resample_poly(x200.astype(float), 1, 2, axis=1), axis=1)
    g = np.log(y[SCALP].std(0) + 1e-6)
    m = np.median(g)
    bad = g > m + 4 * 1.4826 * np.median(np.abs(g - m))
    bad = np.convolve(bad, np.ones(51), "same") > 0.5
    return y * ~bad, 1 - bad.mean()


def load(subj, e, kind="obs"):
    if kind in ("obs", "aas"):
        return finish(np.load(SCRATCH / f"raw200/{subj}_{e}.npz")[kind])
    seg = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")[(9 + e) * SEG_PER_EP:(10 + e) * SEG_PER_EP]
    x = rereference(down(seg.transpose(1, 0, 2).reshape(64, -1).astype(float)))
    if kind == "published+heartbeat":
        x = rereference(heartbeat_subtract(x, np.load(SCRATCH / f"raw200/{subj}_{e}.npz")["r"]))
    return finish(x)


def impulses(t, n):
    s = np.zeros(n)
    i = np.round(np.asarray(t) * FS).astype(int)
    np.add.at(s, i[(i >= 0) & (i < n)], 1)
    return s


def audio(e, t0, n):
    v = np.interp(np.arange(n) / FS - t0, (np.arange(env.shape[1]) + 0.5) / 50, env[e - 1], left=0, right=0)
    v = v / v.std()
    rise = np.maximum(np.gradient(np.convolve(v, np.hanning(9) / np.hanning(9).sum(), "same")), 0)
    return [v - v.mean(), rise / rise.std() - (rise / rise.std()).mean()]


def onsets(e, k):
    """The k strongest rises of the sound, at least 0.5 s apart: events comparable in number to the cuts."""
    v = np.convolve(env[e - 1] / env[e - 1].std(), np.hanning(5) / np.hanning(5).sum(), "same")
    r, out = np.maximum(np.gradient(v), 0), []
    for i in np.argsort(-r):
        if all(abs(i - j) >= 25 for j in out):
            out.append(i)
        if len(out) == k:
            return (np.array(sorted(out)) + 0.5) / 50


class Episode:
    """Regression of one episode; responses to the event regressor for the true timing and for circular shifts of the EEG."""

    def __init__(self, y, good, event, others, rng):
        n, self.good = y.shape[1], good
        self.regs, self.lags = [event - event.mean(), *others], [CUT_L] + [CUT_L if o is others[0] and len(others) == 1 else AUD_L for o in others]
        D = np.concatenate([np.stack([np.roll(r, l) for l in L]) for r, L in zip(self.regs, self.lags)])
        G = D @ D.T
        self.M = np.linalg.inv(G + np.diag(np.r_[np.full(len(CUT_L), 1e-6), np.full(len(G) - len(CUT_L), 1e-2)]) * np.diag(G))[: len(CUT_L)]
        if others:  # remove the other regressors before shifting (Freedman-Lane)
            O = D[len(CUT_L):]
            self.other_fit = np.linalg.solve(O @ O.T + 1e-2 * np.diag(np.diag(O @ O.T)), O @ y.T).T @ O
        else:
            self.other_fit = 0
        self.n = n
        self.true = self.response(y, [0])[0]
        self.shifts = rng.integers(MIN_SHIFT, n - MIN_SHIFT, N_SHIFT)
        self.null = self.response(y - self.other_fit, self.shifts)

    def response(self, y, shifts):
        """shift x channel x lag, baseline corrected, uV per event."""
        fy, out = np.fft.rfft(y), np.zeros((len(shifts), len(y), len(CUT_L)), np.float32)
        xc = [np.fft.irfft(fy * np.conj(np.fft.rfft(r)), n=self.n) for r in self.regs]
        for k, s in enumerate(shifts):
            c = np.concatenate([x[:, (L + s) % self.n] for x, L in zip(xc, self.lags)], 1)
            out[k] = c @ self.M.T / self.good
        return out - out[..., BASE].mean(-1, keepdims=True)


def shared_power(B, w):
    """B: draw x episode x feature. Mean inner product between different episodes, per feature (uV^2)."""
    S = np.einsum("e,def->df", w, B)
    return ((S ** 2).sum(1) - (w ** 2 * (B ** 2).sum(2)).sum(1)) / ((w.sum() ** 2 - (w ** 2).sum()) * B.shape[2])


class Test:
    def __init__(self, eps, ch, win=WIN, seed=0):
        """eps: subject -> list of Episode"""
        rng = np.random.default_rng(seed)
        f = lambda r: r[..., ch, :][..., win].reshape(*r.shape[:-2], -1)
        self.f, self.sub = f, {}
        for s, E in eps.items():
            nul = np.stack([f(e.null) for e in E])  # episode x shift x feature
            w = 1 / (nul ** 2).mean((1, 2))
            pick = rng.integers(0, N_SHIFT, (N_DRAW, len(E)))
            v0 = np.concatenate([shared_power(np.stack([nul[i][p[:, i]] for i in range(len(E))], 1), w) for p in np.array_split(pick, 20)])
            T = np.stack([f(e.true) for e in E])
            v = shared_power(T[None], w)[0]
            jack = np.array([shared_power(np.delete(T, i, 0)[None], np.delete(w, i))[0] for i in range(len(E))])
            self.sub[s] = dict(v=v, null=v0, sd=v0.std(), w=w, pick=pick, nul=nul, se=np.sqrt((len(E) - 1) / len(E) * ((jack - jack.mean()) ** 2).sum()))
        self.stat = sum(d["v"] / d["sd"] for d in self.sub.values())
        self.null = sum(d["null"] / d["sd"] for d in self.sub.values())
        self.crit = np.quantile(self.null, 0.95)
        self.p = (1 + (self.null >= self.stat).sum()) / (1 + N_DRAW)

    def report(self, name):
        z = lambda v, n: (v - n.mean()) / n.std()
        r = {"p": self.p, "z": z(self.stat, self.null)}
        for s, d in self.sub.items():
            r[s] = {"p": (1 + (d["null"] >= d["v"]).sum()) / (1 + N_DRAW), "z": z(d["v"], d["null"]), "power_uv2": d["v"], "se_uv2": d["se"],
                    "null_sd_uv2": d["sd"], "rms_uv": float(np.sign(d["v"]) * np.sqrt(abs(d["v"])))}
        r = json.loads(json.dumps(r, default=float))
        print(f"{name:42s} p {r['p']:.4f} z {r['z']:+.2f} | " + " | ".join(
            f"{s} p {r[s]['p']:.4f} z {r[s]['z']:+.2f} power {r[s]['power_uv2']:+.4f} +- {r[s]['se_uv2']:.4f} uV2 (null sd {r[s]['null_sd_uv2']:.4f}), rms {r[s]['rms_uv']:+.2f} uV" for s in self.sub), flush=True)
        return r

    def detection(self, template, amps):
        """Share of noise realisations in which a response amp * template (per subject: episode x feature) passes the test."""
        out, n = [], 2000
        B = {s: np.stack([d["nul"][i][d["pick"][:n, i]] for i in range(len(d["nul"]))], 1) for s, d in self.sub.items()}
        for a in amps:
            st = sum(shared_power(B[s] + a * template[s][None], d["w"]) / d["sd"] for s, d in self.sub.items())
            out.append(float((st > self.crit).mean()))
        return out


def waveform(kind, t):
    g = lambda m, s: np.exp(-0.5 * ((t - m) / s) ** 2)
    return g(0.11, 0.02) - 0.8 * g(0.18, 0.03) if kind == "P1-N1" else g(0.2, 0.06)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    assert (run / "plan.json").exists()
    res, rng = {}, np.random.default_rng(0)
    gain = {(r["subj"], r["ep"]): r["gain"] for r in json.load(open(SCRATCH / "raw200/quality.json"))}

    def build(kind="obs", source="file", use_audio=True, subjects=SUBJ, pick=None, change=None):
        out = {}
        for s in subjects:
            out[s] = []
            for e in EP:
                y, good = load(s, e, kind)
                if change:
                    y = change(y)
                t0, t = start(s, e, source), cuts[f"ep{e}"]
                if pick:
                    t = t[pick(e)]
                out[s].append(Episode(y, good, impulses(t + t0, y.shape[1]), audio(e, t0, y.shape[1]) if use_audio else [], rng))
        return out

    main = build()
    print("usable share of the samples", {s: [round(float(e.good), 3) for e in main[s]] for s in SUBJ})
    print("PRIMARY")
    primary = Test(main, OCC)
    res["primary"] = primary.report("occipital, 50-350 ms")

    print("SENSITIVITY: artificial occipital response, peak amplitude in the raw EEG (uV), cuts known to +-62 ms")
    amps = np.array([0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10])
    res["sensitivity"] = {"amps": amps.tolist()}
    for shape in ("P1-N1", "slow 200 ms"):
        for label, jit, off in (("exact times", 0, 0), ("frame jitter", 0.0625, 0), ("frame jitter + 0.1 s start error", 0.0625, 0.1)):
            tmpl = {}
            for s in SUBJ:
                rows = []
                for e, E in zip(EP, main[s]):
                    c = cuts[f"ep{e}"] + start(s, e)
                    t = c + rng.uniform(-jit, jit, len(c)) + (rng.normal(0, off) if off else 0)
                    # 1 kHz synthesis, then the same filters
                    n10 = E.n * 10
                    x = np.zeros(n10)
                    i = np.round(t * 1000).astype(int)
                    np.add.at(x, i[(i > 0) & (i < n10)], 1)
                    k = np.arange(-200, 800) / 1000
                    x = np.convolve(x, waveform(shape, k))[200: 200 + n10]
                    x = sosfiltfilt(bp, resample_poly(x, 1, 10))
                    y = np.zeros((64, E.n))
                    y[OCC] = x * gain[s, e]
                    y -= y[SCALP].mean(0)
                    rows.append(primary.f(E.response(y, [0])[0] * E.good))
                tmpl[s] = np.stack(rows)
            d = primary.detection(tmpl, amps)
            at = lambda q: float(np.interp(q, d, amps)) if max(d) >= q else None
            res["sensitivity"][f"{shape}, {label}"] = {"detected": d, "amp80": at(0.8), "amp95": at(0.95)}
            rms = float(np.mean([np.sqrt((v ** 2).mean()) for v in tmpl.values()]))
            print(f"{shape:12s} {label:34s} 80 % at {at(0.8)} uV, 95 % at {at(0.95)} uV; 1 uV peak gives {rms:.2f} uV rms in the window |", [round(v, 2) for v in d], flush=True)

    print("SOUND CONTROL: response to the strongest sound rises, same number of events, cuts in the model")
    FC = np.flatnonzero((np.abs(pos[:, 0]) < 45) & (pos[:, 1] > 0) & (pos[:, 1] < 60) & (pos[:, 2] > 100) & (np.arange(64) < 60))
    print("fronto-central electrodes", (FC + 1).tolist())
    snd = {}
    for s in SUBJ:
        snd[s] = []
        for e in EP:
            y, good = load(s, e)
            t0, n = start(s, e), y.shape[1]
            c = impulses(cuts[f"ep{e}"] + t0, n)
            snd[s].append(Episode(y, good, impulses(onsets(e, len(cuts[f"ep{e}"])) + t0, n), [c - c.mean()], rng))
    res["sound frontocentral"] = Test(snd, FC).report("sound onsets, fronto-central")
    res["sound scalp"] = Test(snd, SCALP).report("sound onsets, whole scalp")
    near = np.mean([np.min(np.abs(onsets(e, len(cuts[f"ep{e}"]))[:, None] - cuts[f"ep{e}"]), 1).__lt__(0.15).mean() for e in EP])
    print("share of sound onsets within 150 ms of a cut", round(float(near), 3))

    print("EXPLORATORY")
    x = res["exploratory"] = {}
    x["frontal"] = Test(main, FRONT).report("1 frontal and face electrodes")
    x["scalp"] = Test(main, SCALP).report("2 whole scalp")
    x["long window"] = Test(main, OCC, slice(25, 80)).report("3 occipital, 50-800 ms")

    def no_face(y):
        f = y[idx([61, 62, 63, 64])]
        return y - (y @ f.T) @ np.linalg.pinv(f @ f.T) @ f

    x["face removed"] = Test(build(change=no_face), OCC).report("4 occipital, face electrodes regressed out")
    x["no audio"] = Test(build(use_audio=False), OCC).report("5 occipital, no sound in the model")
    x["start from audio"] = Test(build(source="audio"), OCC).report("6 occipital, start times from the audio")
    x["no heartbeat cleaning"] = Test(build(kind="aas"), OCC).report("7 occipital, no heartbeat cleaning")
    x["big luminance"] = Test(build(pick=lambda e: np.abs(cuts[f"lum{e}"]) > np.median(np.abs(cuts[f"lum{e}"]))), OCC).report("8 occipital, half with larger brightness step")
    x["published"] = Test(build(kind="published", subjects=("sub01",)), OCC).report("9 occipital, published EEG")
    x["published+heartbeat"] = Test(build(kind="published+heartbeat", subjects=("sub01",)), OCC).report("10 occipital, published EEG + heartbeat")

    print("PROFILE of the primary statistic when the cut times are moved (s: z)")
    prof, cache = {}, {(s, e): load(s, e)[0] for s in SUBJ for e in EP}
    for sh in np.arange(-300, 301, 10):
        st = 0
        for s in SUBJ:
            d = primary.sub[s]
            B = np.stack([primary.f(E.response(cache[s, e] - E.other_fit, [sh])[0]) for e, E in zip(EP, main[s])])
            st += shared_power(B[None], d["w"])[0] / d["sd"]
        prof[f"{sh / FS:+.1f}"] = round(float((st - primary.null.mean()) / primary.null.std()), 2)
    print(prof)
    res["profile"] = prof

    q = {}
    for e in EP:
        seg = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")[(9 + e) * SEG_PER_EP:(10 + e) * SEG_PER_EP]
        y = sosfiltfilt(butter(4, [1, 20], "band", fs=200, output="sos"), rereference(down(seg.transpose(1, 0, 2).reshape(64, -1).astype(float))), axis=1)
        r = np.load(SCRATCH / f"raw200/sub01_{e}.npz")["r"]
        rr = int(np.median(np.diff(r)))
        share = locked_share(y, r[r + rr < y.shape[1]][:, None] + np.arange(rr))
        q[e] = [round(float(np.median(1.4826 * np.median(np.abs(y[OCC]), 1))), 2), round(float(np.median(share[OCC])), 3), round(float(np.median(share[SCALP])), 3)]
    print("published EEG, subject 1: occipital sd uV, heartbeat-locked share occipital and scalp", q)
    res["published_quality"] = q

    mean = {}
    for name, eps in (("cuts", main), ("sound", snd)):
        for s in SUBJ:
            w = Test({s: eps[s]}, SCALP).sub[s]["w"]
            mean[f"{name}_{s}"] = np.einsum("e,ecl->cl", w / w.sum(), np.stack([E.true for E in eps[s]]))
            nul = np.einsum("e,ekcl->kcl", w / w.sum(), np.stack([E.null[:500] for E in eps[s]]))
            mean[f"{name}_{s}_sd"] = nul.std(0)
    np.savez(run / "responses.npz", lags=CUT_L / FS, pos=pos, **mean)
    json.dump(res, open(run / "results.json", "w"), indent=1)
