"""Turn the downloaded files of one subject into plain arrays (no pickles afterwards). Run with python -I.

Usage: prepare.py DATA_DIR OUT_DIR SUBJECT
Output OUT_DIR/sub-0X/: eeg.npy (trial x 127 x 360, 100 Hz, -0.1 to 3.5 s, volts as published), trials.csv, eye.npy (trial x 3 x 180, 50 Hz),
eye_trials.csv, info.json. The published EEG is already low-passed at 40 Hz, so every fifth sample of 500 Hz is kept.
"""
import argparse
import csv
import io
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

SAFE = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("argparse", "Namespace")}


class Restricted(pickle.Unpickler):
    """Only plain numpy containers and the empty Namespace class can be built from the downloaded metadata."""

    def find_class(self, module, name):
        if (module, name) not in SAFE:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        if name == "Namespace":
            return argparse.Namespace
        if name == "ndarray" or name == "dtype":
            return getattr(np, name)
        import numpy._core.multiarray as m
        return getattr(m, name)


def load_dict(path):
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        shape, _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        assert shape == () and dtype == object
        return Restricted(io.BytesIO(f.read())).load().item()


def convert(kind, key, step):
    d = data / kind / f"sub-{sub:02}"
    meta = load_dict(d / f"sub-{sub:02}_{'eeg' if kind == 'eeg' else 'eyetracking'}_metadata.npy")
    times = np.asarray(meta["times"], float)
    keep = np.arange(0, len(times), step)
    rows, parts, info = [], [], {"n_times_original": len(times), "times": np.round(times[keep], 4).tolist(), "sessions": []}
    for s in range(1, 9):
        ses = f"ses-{s:02}"
        with h5py.File(d / f"sub-{sub:02}_{ses}_preprocessed_{'eeg' if kind == 'eeg' else 'eyetracking'}.h5", "r") as f:
            assert list(f) == [key], list(f)
            x = f[key][:]
        ids, run, tr = (np.asarray(meta[k][ses]).astype(int) for k in ("stimulus_id", "run_number", "trial_number"))
        assert len(x) == len(ids) == len(run) == len(tr) and x.shape[2] == len(times)
        info["sessions"].append(dict(session=s, shape=list(x.shape), nan_fraction=float(np.isnan(x).mean()), inf=int(np.isinf(x).sum()),
                                     sd=np.nanstd(x, axis=(0, 2)).tolist() if kind != "eeg" else float(np.nanstd(x)), max_abs=float(np.nanmax(np.abs(x))),
                                     flat_channels=int((np.nanstd(x, axis=(0, 2)) < 1e-9).sum())))
        parts.append(x[:, :, keep].astype(np.float32))
        rows += [(s, r, t, i) for r, t, i in zip(run, tr, ids)]
        # presentation order of the released metadata against the order file of the experiment
        print(kind, info["sessions"][-1] if kind != "eeg" else {k: v for k, v in info["sessions"][-1].items()}, "duplicated (run, trial):", len(rows[-len(ids):]) - len(set((r, t) for _, r, t, _ in rows[-len(ids):])), flush=True)
    x = np.concatenate(parts)
    np.save(out / ("eeg.npy" if kind == "eeg" else "eye.npy"), x)
    with open(out / ("trials.csv" if kind == "eeg" else "eye_trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "run", "trial", "video"])
        w.writerows(rows)
    ids = np.array([r[3] for r in rows])
    n = Counter(ids.tolist())
    for name, vids in (("train", range(1, 1001)), ("test", range(1001, 1103))):
        info[f"repetitions_{name}"] = {int(k): int(v) for k, v in sorted(Counter(n.get(v, 0) for v in vids).items())}
        print(kind, name, "videos by number of kept repetitions", info[f"repetitions_{name}"])
    info["n_trials"], info["id_range"] = len(ids), [int(ids.min()), int(ids.max())]
    if kind == "eeg":
        info["ch_names"] = [str(c) for c in meta["ch_names"]]
        info["noise_ceiling_max_by_channel"] = np.nanmax(meta["noise_ceiling"], 1).tolist()
        info["noise_ceiling_mean_over_time"] = np.nanmean(meta["noise_ceiling"], 0)[keep].tolist()
        info["preprocessing_args"] = {k: str(v) for k, v in vars(meta["args"]).items()} if "args" in meta else None
    return info


if __name__ == "__main__":
    data, sub = Path(sys.argv[1]), int(sys.argv[3])
    out = Path(sys.argv[2]) / f"sub-{sub:02}"
    out.mkdir(parents=True, exist_ok=True)
    info = {"eeg": convert("eeg", "eeg", 5), "eye": convert("eyetracking", "eyetracking", 10)}
    json.dump(info, open(out / "info.json", "w"), indent=1)
    e = info["eeg"]
    print("channels", len(e["ch_names"]), e["ch_names"])
    print("times", e["times"][:3], e["times"][-2:], len(e["times"]), "args", e["preprocessing_args"], "noise ceiling by channel, max", max(e["noise_ceiling_max_by_channel"]))
