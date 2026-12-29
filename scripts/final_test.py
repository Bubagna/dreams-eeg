"""One-off evaluation on the two test episodes with a configuration frozen beforehand.

Usage: final_test.py RUN_DIR     RUN_DIR/frozen.json must exist; refuses to run if RUN_DIR/test_results.json exists.
Train on S09E01-08, test on S09E09-10. Fixed number of steps, no selection on the test episodes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from common import SCRATCH
from retrieval_data import N_CLIP, N_FRAME, TEST_EP, TRAIN_EP, load_frames
from retrieval_metrics import METRICS, block_bootstrap, evaluate, rank_matrices, ranks, shift_profile, shift_test, summary
from train_encoder import DEV, Targets, eeg_for, position_matched, predict, train
from train_ridge import clip_features, fit_predict, frame_features, position_features, scores, unit

run = Path(sys.argv[1])
text = (run / "frozen.json").read_text()
frozen = json.loads(text)
out_file = run / "test_results.json"
assert not out_file.exists(), "the test episodes were already evaluated"
print("frozen.json sha256", hashlib.sha256(text.encode()).hexdigest())
results, saved, n = {}, {}, N_CLIP


def full_report(name, S, keep=True):
    r = {"metrics": evaluate(S, n), "matched_pct": position_matched(S)["pct"]}
    for kind, R in rank_matrices(S, n).items():
        nc = R.shape[1] if kind == "all" else n
        r[f"shift_{kind}"], r[f"ci_{kind}"] = shift_test(R, n, nc), block_bootstrap(np.diag(R), n, nc)
        if kind == "episode":
            r["profile"] = {s: v["pct"] for s, v in shift_profile(R, n, nc).items()}
            r["per_episode"] = [summary(np.diag(R)[a:a + n], n) for a in (0, n)]
            i = np.arange(len(R))
            loc = [np.concatenate([R[a + np.arange(n), a + (np.arange(n) + s) % n] for a in (0, n)]) for s in range(-10, 11) if abs(s) >= 3]
            r["local_pct"] = float(np.mean([summary(v, n)["pct"] for v in loc]))
    # EEG shuffled over all test clips
    rng, perm = np.random.default_rng(0), []
    Ra = ranks(S)
    for _ in range(2000):
        perm.append(summary(Ra[rng.permutation(len(S)), np.arange(len(S))], len(S)))
    r["eeg_shuffled_all"] = {m: [float(np.mean([p[m] for p in perm])), *[float(q) for q in np.percentile([p[m] for p in perm], [2.5, 97.5])]] for m in METRICS}
    results[name] = r
    if keep:
        saved[name] = S.astype(np.float32)
    for kind in ("all", "episode"):
        m, t, ci = r["metrics"][kind], r[f"shift_{kind}"], r[f"ci_{kind}"]
        print(f"{name:22s} {kind:7s} " + "  ".join(f"{k} {m[k]:.4f} [{ci[k][0]:.4f}, {ci[k][1]:.4f}] p {t[k]['p']:.3f}" for k in METRICS))
    print(f"{'':22s} matched {r['matched_pct']:.4f} local {r['local_pct']:.4f} per episode {[round(p['pct'], 4) for p in r['per_episode']]} shift null pct {r['shift_episode']['pct']['null_mean']:.4f} sd {r['shift_episode']['pct']['null_sd']:.4f}", flush=True)


F_tr, F_te = load_frames(TRAIN_EP), load_frames(TEST_EP)
rc, c = frozen["ridge"], frozen["encoder"]
blocks = lambda Y: Y.reshape(-1, N_FRAME, Y.shape[-1])

T = Targets(F_tr, rc)
Ytr, Yte = T(F_tr), blocks(T(F_te))
feat = frame_features if rc["kind"] == "frame" else clip_features
Etr, Ete = eeg_for(rc), eeg_for(rc, TEST_EP)
full_report("ridge", scores(fit_predict(rc["kind"], feat(Etr), Ytr, feat(Ete), [rc["alpha"]])[0], Yte, rc["level"]))

# time in the episode only, plain targets
Tp = Targets(F_tr, {**rc, "depos": False})
full_report("position only", scores(fit_predict("position", position_features(8), Tp(F_tr), position_features(2), [100.0])[0], blocks(Tp(F_te)), "mean"))

T = Targets(F_tr, c)
Ytr, Yte = torch.tensor(T(F_tr), device=DEV), blocks(T(F_te))
Etr, Ete = torch.tensor(eeg_for(c), device=DEV), torch.tensor(eeg_for(c, TEST_EP), device=DEV)
for pairing, label in (("true", "encoder"), ("shuffled", "pairs shuffled"), ("shifted", "pairs shifted")):
    preds = []
    for seed in frozen["seeds"]:
        model, _ = train(Etr, Ytr, {**c, "pairing": pairing}, seed)
        preds.append(predict(model, Ete, c))
        results[f"{label} seed {seed}"] = {"metrics": evaluate(scores(preds[-1], Yte, frozen["level"]), n)}
        if pairing == "true":
            torch.save(model.state_dict(), run / f"encoder_seed{seed}.pt")
    for kind in ("all", "episode"):
        v = np.array([[results[f"{label} seed {s}"]["metrics"][kind][m] for m in METRICS] for s in frozen["seeds"]])
        print(f"{label:22s} {kind:7s} seeds mean/sd " + "  ".join(f"{m} {a:.4f}/{b:.4f}" for m, a, b in zip(METRICS, v.mean(0), v.std(0, ddof=1))))
    full_report(f"{label} ensemble", scores(np.mean([unit(p) for p in preds], 0), Yte, frozen["level"]))

# positive control: same encoder, audio envelope instead of SigLIP
a = frozen["audio"]
env = np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, -1)[:, : n * 200].astype(np.float64)
env = sosfiltfilt(butter(2, [0.5, 8], "band", fs=50, output="sos"), env, axis=-1)
env = (env - env.mean(-1, keepdims=True)) / env.std(-1, keepdims=True)
A = lambda eps: env[[e - 1 for e in eps]].reshape(len(eps), n * N_FRAME, 25).astype(np.float32)
zc = lambda v: unit((v := v.reshape(len(v), -1)) - v.mean(-1, keepdims=True))
Etr, Ete = torch.tensor(eeg_for(a), device=DEV), torch.tensor(eeg_for(a, TEST_EP), device=DEV)
preds = [zc(predict(train(Etr, torch.tensor(A(TRAIN_EP), device=DEV), a, s)[0], Ete, a)) for s in frozen["seeds"]]
full_report("audio ensemble", np.mean(preds, 0) @ zc(blocks(A(TEST_EP))).T)

np.savez_compressed(run / "test_scores.npz", **saved)
json.dump(results, open(out_file, "w"), indent=1)
