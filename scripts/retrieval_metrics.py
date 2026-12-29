"""Retrieval metrics and the statistics that respect the similarity of neighbouring clips.

score[i, j]: similarity of the EEG of clip i with video j. Clips are ordered by episode and time.
"""
import numpy as np

METRICS = ["top1", "top5", "top10", "medrank", "pct"]
CHANCE_K = (1, 5, 10)


def ranks(score):
    """rank[i, j]: 1 + number of videos preferred to j by the EEG of clip i, ties count half."""
    s = np.sort(score, 1)
    lo = np.stack([np.searchsorted(a, b, "left") for a, b in zip(s, score)])
    hi = np.stack([np.searchsorted(a, b, "right") for a, b in zip(s, score)])
    return score.shape[1] - (lo + hi) / 2 + 0.5


def rank_matrices(score, n):
    """All candidates, and only those of the same episode (nan elsewhere)."""
    own = np.full(score.shape, np.nan)
    for a in range(0, len(score), n):
        own[a:a + n, a:a + n] = ranks(score[a:a + n, a:a + n])
    return {"all": ranks(score), "episode": own}


def summary(r, n_cand):
    out = {f"top{k}": float((r <= k).mean()) for k in CHANCE_K}
    out["medrank"] = float(np.median(r))
    out["pct"] = float(1 - (r - 1).mean() / (n_cand - 1))
    return out


def n_candidates(kind, R, n):
    return R.shape[1] if kind == "all" else n


def paired(R, n, shifts):
    """Rank of video (i + shift) mod n of the same episode for every EEG clip; one shift per episode."""
    i = np.arange(n)
    return np.concatenate([R[a + i, a + (i + s) % n] for a, s in zip(range(0, len(R), n), shifts)])


def evaluate(score, n):
    out = {}
    for kind, R in rank_matrices(score, n).items():
        out[kind] = summary(np.diag(R), n_candidates(kind, R, n))
    return out


def shift_test(R, n, n_cand, n_draw=20000, min_shift=5, seed=0):
    """Circular shifts within the episode keep both autocorrelations and break only the alignment.

    Returns for each metric: observed, null mean, null sd, one-sided p.
    """
    n_ep, rng = len(R) // n, np.random.default_rng(seed)
    legal = np.arange(min_shift, n - min_shift + 1)
    per_ep = {}
    for e in range(n_ep):
        block = R[e * n:(e + 1) * n, e * n:(e + 1) * n]
        i = np.arange(n)
        per_ep[e] = np.stack([block[i, (i + s) % n] for s in range(n)])
    obs = summary(np.concatenate([per_ep[e][0] for e in range(n_ep)]), n_cand)
    draws = np.stack([rng.choice(legal, n_draw) for _ in range(n_ep)], 1)
    null = {}
    for k in CHANCE_K:
        hit = np.stack([(per_ep[e] <= k).mean(1) for e in range(n_ep)])
        null[f"top{k}"] = np.mean([hit[e][draws[:, e]] for e in range(n_ep)], 0)
    pct = np.stack([1 - (per_ep[e] - 1).mean(1) / (n_cand - 1) for e in range(n_ep)])
    null["pct"] = np.mean([pct[e][draws[:, e]] for e in range(n_ep)], 0)
    sub = draws[:2000]
    null["medrank"] = np.array([np.median(np.concatenate([per_ep[e][s[e]] for e in range(n_ep)])) for s in sub])
    out = {}
    for m, v in null.items():
        better = (v <= obs[m] + 1e-12) if m == "medrank" else (v >= obs[m] - 1e-12)
        out[m] = {"obs": obs[m], "null_mean": float(v.mean()), "null_sd": float(v.std()), "p": float((1 + better.sum()) / (1 + len(v)))}
    return out


def shift_profile(R, n, n_cand, max_shift=15):
    """Metrics when the EEG of clip i is paired with video i + s, without wrapping."""
    n_ep, out = len(R) // n, {}
    for s in range(-max_shift, max_shift + 1):
        i = np.arange(max(0, -s), min(n, n - s))
        r = np.concatenate([R[a + i, a + i + s] for a in range(0, n_ep * n, n)])
        out[s] = summary(r, n_cand)
    return out


def block_bootstrap(r, n, n_cand, block=20, n_boot=5000, seed=0):
    """95 % interval, resampling circular blocks of 80 s within each episode; candidates stay fixed."""
    rng, n_ep = np.random.default_rng(seed), len(r) // n
    r = r.reshape(n_ep, n)
    nb = int(np.ceil(n / block))
    start = rng.integers(0, n, (n_boot, n_ep, nb))
    idx = ((start[..., None] + np.arange(block)) % n).reshape(n_boot, n_ep, -1)[..., :n]
    x = np.take_along_axis(np.broadcast_to(r, (n_boot, n_ep, n)), idx, 2).reshape(n_boot, -1)
    v = {f"top{k}": (x <= k).mean(1) for k in CHANCE_K}
    v["medrank"], v["pct"] = np.median(x, 1), 1 - (x - 1).mean(1) / (n_cand - 1)
    return {m: [float(q) for q in np.percentile(a, [2.5, 97.5])] for m, a in v.items()}
