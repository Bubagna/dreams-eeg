"""Convert one subject like ../prepare.py, but drop the trials of the 102 test videos and never read the noise ceiling (it comes from them). Run with python -I.

Usage: prepare_train.py DATA_DIR OUT_DIR SUBJECT
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import load_dict  # noqa: E402

data, sub = Path(sys.argv[1]), int(sys.argv[3])
out = Path(sys.argv[2]) / f"sub-{sub:02}"
out.mkdir(parents=True)  # stops if the subject was already converted
info = {"note": "trials of the test videos (1001-1102) were dropped on purpose"}
for kind, long, step in (("eeg", "eeg", 5), ("eye", "eyetracking", 10)):
    d = data / long / f"sub-{sub:02}"
    meta = load_dict(d / f"sub-{sub:02}_{long}_metadata.npy")
    times = np.asarray(meta["times"], float)
    keep, rows, parts, ses_info = np.arange(0, len(times), step), [], [], []
    for s in range(1, 9):
        ses = f"ses-{s:02}"
        ids, run, tr = (np.asarray(meta[k][ses]).astype(int) for k in ("stimulus_id", "run_number", "trial_number"))
        with h5py.File(d / f"sub-{sub:02}_{ses}_preprocessed_{long}.h5", "r") as f:
            assert list(f) == [long] and f[long].shape[0] == len(ids) == len(run) == len(tr) and f[long].shape[2] == len(times), (list(f), f[long].shape)
            x = f[long][:]
        j = ids <= 1000
        n_all, x, ids, run, tr = len(ids), x[j], ids[j], run[j], tr[j]
        sd = np.nanstd(x, axis=(0, 2))
        ses_info.append(dict(session=s, kept_trials_all_videos=n_all, shape=list(x.shape), nan_fraction=float(np.isnan(x).mean()), inf=int(np.isinf(x).sum()), flat_channels=np.flatnonzero(sd < 1e-9).tolist(),
                             sd_median=float(np.median(sd)), sd_max=float(sd.max()), max_abs=float(np.nanmax(np.abs(x))), duplicated=len(ids) - len(set(zip(run, tr))),
                             sorted=bool((np.diff(run * 100 + tr) > 0).all()), runs=[int(run.min()), int(run.max())], trials=[int(tr.min()), int(tr.max())], quarters=sorted(set(((ids - 1) // 250).tolist()))))
        print(kind, ses_info[-1], flush=True)
        parts.append(x[:, :, keep].astype(np.float32))
        rows += [(s, r, t, i) for r, t, i in zip(run, tr, ids)]
    np.save(out / f"{kind}.npy", np.concatenate(parts))
    with open(out / ("trials.csv" if kind == "eeg" else "eye_trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "run", "trial", "video"])
        w.writerows(rows)
    n = Counter(r[3] for r in rows)
    info[kind] = dict(n_trials=len(rows), n_times_original=len(times), times=np.round(times[keep], 4).tolist(), sessions=ses_info, repetitions_train={int(k): int(v) for k, v in sorted(Counter(n.get(v, 0) for v in range(1, 1001)).items())})
    if kind == "eeg":
        info[kind]["ch_names"] = [str(c) for c in meta["ch_names"]]
        info[kind]["preprocessing_args"] = {k: str(v) for k, v in vars(meta["args"]).items()} if "args" in meta else None
    print(kind, info[kind]["n_trials"], "trials; repetitions", info[kind]["repetitions_train"], "times", times[0], times[-1], len(times), flush=True)
json.dump(info, open(out / "info.json", "w"), indent=1)
ref = json.load(open(out.parent / "sub-01/info.json"))
print("same channel names and order as subject 1:", ref["eeg"]["ch_names"] == info["eeg"]["ch_names"], "| same times:", ref["eeg"]["times"] == info["eeg"]["times"], ref["eye"]["times"] == info["eye"]["times"])
print("args", info["eeg"]["preprocessing_args"])
a, b = ({(r["session"], r["run"], r["trial"]): r["video"] for r in csv.DictReader(open(out / f))} for f in ("trials.csv", "eye_trials.csv"))
common = set(a) & set(b)
with_eye = Counter(a[k] for k in common)
print("EEG trials with eye data", len(common), "of", len(a), "| same video:", all(a[k] == b[k] for k in common), "| videos by number of trials with EEG and eyes", sorted(Counter(with_eye.get(str(v), 0) for v in range(1, 1001)).items()))
