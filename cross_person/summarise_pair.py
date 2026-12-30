"""Statistics of P1 (PAIR). Usage: summarise_pair.py RUN_DIR"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t as T

warnings.simplefilter("ignore")
RUN, out = Path(sys.argv[1]), {}
TARGETS = ("20 classes", "4 classes", "human", "face", "fast")


def stats(v, null):
    n, m, se = len(v), v.mean(), v.std(ddof=1) / len(v) ** 0.5
    h = T.ppf(0.975, n - 1) * se
    return dict(value=float(m), ci=[float(m - h), float(m + h)], p_people=float(2 * T.sf(abs(m - null) / se, n - 1)), above=int((v > null).sum()), n=n, visible=float((T.ppf(0.975, n - 1) + T.ppf(0.8, n - 1)) * se), people=v.tolist())


for mode in ("broken", "true"):
    z = np.load(RUN / f"pair_cross_{mode}.npz")
    A, pos, pred, Y, G, am = z["auc"], z["position"], z["pred"], z["columns"], z["group"], z["amounts"]
    r = rankdata(pred[..., 3:, :], axis=-2)  # model, person, recording, block, amount, clip, column
    rbar = np.nanmean(r, (1, 2))
    rng, null = np.random.default_rng(3), []

    def group_auc(perm):
        """Mean AUC per model and amount, averaged over columns of a target, targets and blocks, with the labels of a block permuted."""
        tot = 0
        for b in range(5):
            y = Y[b * 50 + 3:b * 50 + 50][perm[b]]
            n1, n0 = y.sum(0), len(y) - y.sum(0)
            a = (np.einsum("macj,cj->maj", rbar[:, b], y) - n1 * (n1 + 1) / 2) / (n1 * n0)
            ok = (n1 > 0) & (n0 > 0)
            tot = tot + np.mean([a[..., ok & (G == i)].mean(-1) for i in range(5)], 0) / 5
        return tot
    obs = group_auc([np.arange(47)] * 5)
    # AUC per person again, ties counted half: with one block of the new person some classes have no example, their prediction is constant and `argsort` in pair_cross.py ordered the ties arbitrarily
    B, Q = np.full(A.shape, np.nan), np.full(A.shape, np.nan)
    for b in range(5):
        for dst, src in ((B, b), (Q, (b + 1) % 5)):
            y = Y[src * 50 + 3:src * 50 + 50]
            n1, n0 = y.sum(0), 47 - y.sum(0)
            a, ok = (np.einsum("mptacj,cj->mptaj", r[:, :, :, b], y) - n1 * (n1 + 1) / 2) / (n1 * n0), (n1 > 0) & (n0 > 0)
            for i in range(5):
                dst[:, :, :, b, :, i] = a[..., ok & (G == i)].mean(-1)
    print("largest change per amount because of ties", np.nanmax(np.abs(np.nanmean(A, (1, 2, 3, 5)) - np.nanmean(B, (1, 2, 3, 5))), 0).round(5))
    A, pos = B, Q
    assert np.allclose(obs, np.nanmean(A, (1, 2, 3, 5)), atol=1e-5, equal_nan=True)
    null = np.array([group_auc([rng.permutation(47) for _ in range(5)]) for _ in range(5000)])
    res = {}
    for a, k in enumerate(am):
        for m, name in enumerate(("own", "own + others")):
            if k or m:
                v = np.nanmean(A[m, :, :, :, a], (1, 2, 3))
                q = res[f"{name} {k * 50}"] = stats(v, 0.5)
                q["p_labels"] = float((1 + (null[:, m, a] >= obs[m, a] - 1e-12).sum()) / 5001)
                q["position"] = stats(np.nanmean(pos[m, :, :, :, a], (1, 2, 3)), 0.5)
                q["targets"] = {t: float(np.nanmean(A[m, :, :, :, a, i])) for i, t in enumerate(TARGETS)}
        if k:
            q = res[f"difference {k * 50}"] = stats(np.nanmean(A[1, :, :, :, a], (1, 2, 3)) - np.nanmean(A[0, :, :, :, a], (1, 2, 3)), 0)
            d = null[:, 1, a] - null[:, 0, a]
            q["p_labels"] = float((1 + (np.abs(d - d.mean()) >= abs(obs[1, a] - obs[0, a] - d.mean())).sum()) / 5001)
            q["p"] = max(q["p_people"], q["p_labels"])
    a, b = res["difference 200"], res["difference 400"]
    lo, hi = sorted((a, b), key=lambda x: x["p"])
    lo["holm"], hi["holm"] = min(1, 2 * lo["p"]), min(1, max(2 * lo["p"], hi["p"]))
    out[mode] = res
    print("\n==", mode)
    for k, q in res.items():
        print(f"{k:18s} {q['value']:.4f} [{q['ci'][0]:.4f}, {q['ci'][1]:.4f}] p people {q['p_people']:.4f} labels {q['p_labels']:.4f} above {q['above']}/20 visible {q['visible']:.4f}", f"Holm {q['holm']:.4f}" if "holm" in q else "",
              f"position {q['position']['value']:.4f} p {q['position']['p_people']:.3f}" if "position" in q else "", {t: round(v, 3) for t, v in q.get("targets", {}).items()})
json.dump(out, open(RUN / "summary_pair.json", "w"), indent=1)
