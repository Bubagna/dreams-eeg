"""Secondary check on the 102 test videos, already used on 23 Dec: not independent. Trained on all 1000 training videos, once. Usage: testset.py SUBJECT OUT_DIR"""
import json
import sys
from pathlib import Path

from sem import *
from emd import boot, label_test, ranks

sub, out = int(sys.argv[1]), Path(sys.argv[2])
assert not (out / "testset.json").exists(), "already run"
S, tr, te = Subject(sub), np.arange(N_TRAIN), np.arange(N_TRAIN, 1102)
Y, MOT, CAT = np.load(ROOT / "targets/semantic.npy").astype(float), motion_features(), categories()[0].astype(float)
inner = folds(seed=100)
R, r2, _ = remove(Model(MOT, tr, te, inner), Y)
T = {"semantic": project(Y, tr, te), "semantic - motion": project(R, tr, te)}
res, raw = {"motion -> semantic R2": float(r2)}, {}
for name, X in {"early raw": S.features(0, 1.0, tr), "sustained raw": S.features(1.0, 2.9, tr), "sustained eyes": S.features(1.0, 2.9, tr, eyes=True), "sustained poly+eyes": S.features(1.0, 2.9, tr, poly=True, eyes=True),
                "sustained eyes only": S.eye_features(1.0, 2.9, tr), "before raw": S.features(-0.1, 0, tr)}.items():
    M = Model(X, tr, te, inner)
    for k, Z in T.items():
        s, al = M.retrieval(Z[tr], Z[te])
        v, raw[f"{name} | {k}"] = diag_pct(s), s
        res[f"{name} | {k}"] = dict(rank=float(v.mean()), ci=boot(v), p=label_test(ranks(s))["p"], alpha=al)
        print(name, k, res[f"{name} | {k}"], flush=True)
    p, al = M.labels(CAT[tr], None)
    raw[f"{name} | categories"] = p
    y = CAT[te] > 0.5
    a, rng = auc(p, y), np.random.default_rng(0)
    b = [np.nanmean(auc(p[i], y[i])) for i in rng.integers(0, 102, (5000, 102))]
    nul = [np.nanmean(auc(p, y[rng.permutation(102)])) for _ in range(10000)]
    res[f"{name} | categories"] = dict(auc=float(a.mean()), ci=np.percentile(b, [2.5, 97.5]).tolist(), p=float((1 + (np.array(nul) >= a.mean()).sum()) / 10001), single=a.tolist())
    print(name, "categories", res[f"{name} | categories"], flush=True)
np.savez(out / "testset_scores.npz", **raw)
json.dump(res, open(out / "testset.json", "w"), indent=1)
