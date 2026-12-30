"""P1: category decoding of clips never seen, new person's own trials against own plus 19 others. Watch epochs of PAIR. Usage: pair_cross.py true | broken"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pair"))
import pair as pr  # noqa: E402
from cross import *  # noqa: E402,F403
from cross import unit  # noqa: E402

mode = sys.argv[1]
dst = RUN / f"pair_cross_{mode}.npz"
assert not dst.exists()
FEAT, WEIGHTS, AMOUNTS = Path.home() / "dreams/runs/pair_transfer/features", (0.001, 0.01, 0.03, 0.1, 0.3, 1.0), (0, 1, 2, 4, 8)  # blocks of 50 trials of the new person
NAMES5 = ("20 classes", "4 classes", "human", "face", "fast")
L = pr.labels()
if mode == "broken":  # clips permuted inside blocks, the same for everybody
    rng = np.random.default_rng(31)
    q = np.concatenate([b * 50 + rng.permutation(50) for b in range(5)])
    L = {k: v[q] for k, v in L.items()}
COLS = np.concatenate([np.eye(L[k].max() + 1)[L[k]][:, 1 if L[k].max() == 1 else 0:] for k in NAMES5], 1)  # 250 x 27
GROUP = np.concatenate([[i] * (1 if L[k].max() == 1 else L[k].max() + 1) for i, k in enumerate(NAMES5)])
C, G5 = torch.as_tensor(COLS, dtype=torch.float32, device=DEV), torch.as_tensor(GROUP, device=DEV)
BLOCK, t0 = pr.BLOCK, time.time()


def person(s):
    """recording x clip x feature: V and P, whitened per recording with the covariance of all its trials (no labels), both families with the same total weight"""
    out = []
    for r in (1, 2, 3):
        q = pr.prepare(dict(np.load(FEAT / f"{s:02}_{r}.npz")))
        x = []
        for k in ("Vw", "Pw"):
            a = torch.as_tensor(q[k], device=DEV)
            z = a.reshape(-1, a.shape[-1]).double()
            W = inverse_root(z.T @ z / len(z)).float()
            x.append((a @ W).flatten(1) / (a.shape[1] * a.shape[2]) ** 0.5)
        out.append(torch.cat(x, 1))
    return torch.stack(out)


X = {s: person(s) for s in range(1, 21)}
print("features", X[1].shape, f"{time.time() - t0:.0f} s", flush=True)


def auc(p, blk, lab_blk=None):
    """p: ... x 50 x 27 predictions for the clips of block blk. Mean AUC per target (first three clips left out). lab_blk: labels of the same positions in another block."""
    p, y = p[..., 3:, :], C[torch.as_tensor(np.flatnonzero(BLOCK == (blk if lab_blk is None else lab_blk)), device=DEV)][3:]
    n1, n0 = y.sum(0), (1 - y).sum(0)
    r = p.argsort(-2).argsort(-2).float() + 1
    a = ((r * y).sum(-2) - n1 * (n1 + 1) / 2) / (n1 * n0)
    ok = (n1 > 0) & (n0 > 0)
    return torch.stack([a[..., ok & (G5 == i)].mean(-1) for i in range(5)], -1)


def grams(who, blocks):
    i = torch.as_tensor(np.flatnonzero(np.isin(BLOCK, blocks)), device=DEV)
    g = [Gram(X[s][:, i].mean(0), C[i]) for s in who]
    h = object.__new__(Gram)
    h.A, h.B, h.n = sum(a.A for a in g), sum(a.B for a in g), sum(a.n for a in g)
    return h


def own(s, t, blocks, k):
    """First k blocks of the two other recordings, in presentation order; a clip seen in both is averaged."""
    seq = [(r, b) for r in ((t + 1) % 3, (t + 2) % 3) for b in blocks][:k]
    clips = sorted({b for _, b in seq})
    x, y = [], []
    for b in clips:
        i = torch.as_tensor(np.flatnonzero(BLOCK == b), device=DEV)
        x.append(torch.stack([X[s][r, i] for r, c in seq if c == b]).mean(0)), y.append(C[i])
    return Gram(torch.cat(x), torch.cat(y))


def predict(Go, Gn, xt, w, alphas):
    parts = ([Gn] if Gn else []) + ([Go] if w is not None else [])
    W = ridge(parts, [1.0, w][:len(parts)] if Gn else [1.0], alphas)
    return (xt - (Gn.mx if Gn else 0))[None] @ W


def configs(k):
    return {"c": [None] if k else [], "d": list(WEIGHTS) if k else [1.0]}


chosen, A = {}, np.full((2, 20, 3, 5, len(AMOUNTS), 5), np.nan)
pos, pred = np.full_like(A, np.nan), np.full((2, 20, 3, 5, len(AMOUNTS), 50, C.shape[1]), np.nan, np.float32)
rng = np.random.default_rng(8)
for P in range(1, 21):
    for b in range(5):
        rest, acc = [c for c in range(5) if c != b], {}
        for j, Q in enumerate(rng.permutation([s for s in range(1, 21) if s != P])[:4]):  # choice of the settings: P and block b absent
            Q, g, t = int(Q), rest[j], int(rng.integers(3))
            tr = [c for c in rest if c != g]
            Go, xt = grams([s for s in X if s not in (P, Q)], tr), X[Q][t, torch.as_tensor(np.flatnonzero(BLOCK == g), device=DEV)]
            for k in AMOUNTS:
                Gn = own(Q, t, tr, {4: 3, 8: 6}.get(k, k)) if k else None
                for m, ws in configs(k).items():
                    for w in ws:
                        acc.setdefault((m, k), {}).setdefault(w, []).append(auc(predict(Go, Gn, xt, w, ALPHAS), g).mean(-1).cpu().numpy())
        best = {}
        for key, d in acc.items():
            d = {w: np.mean(v, 0) for w, v in d.items()}
            w = max(d, key=lambda w: d[w].max())
            best[key] = (w, float(ALPHAS[int(d[w].argmax())]))
        chosen[P, b] = best
        Go, i = grams([s for s in X if s != P], rest), torch.as_tensor(np.flatnonzero(BLOCK == b), device=DEV)
        for t in range(3):
            for a, k in enumerate(AMOUNTS):
                Gn = own(P, t, rest, k) if k else None
                for m, name in enumerate("cd"):
                    if name == "c" and not k:
                        continue
                    w, al = best[name, k]
                    p = predict(Go, Gn, X[P][t, i], w, [al])[0]
                    A[m, P - 1, t, b, a], pos[m, P - 1, t, b, a] = auc(p, b).cpu().numpy(), auc(p, b, (b + 1) % 5).cpu().numpy()
                    pred[m, P - 1, t, b, a] = p.cpu().numpy()
    print(P, f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(dst, auc=A, position=pos, pred=pred, columns=COLS, group=GROUP, amounts=AMOUNTS, chosen=json.dumps({str(k): {str(a): b for a, b in v.items()} for k, v in chosen.items()}))
if mode == "broken":
    print("AUC by amount, own | own + others", np.nanmean(A, (1, 2, 3, 5)).round(4).tolist())
