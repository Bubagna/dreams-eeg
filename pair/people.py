"""Per-person tests, size of the transfer against the ceiling given by WW and RR, comparison with the simulated trace (exploratory). Usage: people.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair import *  # noqa: E402,F403

P, out, x = local_perms(10000), {}, {}
F = [np.load(RUN / f"recall/{s:02}.npz") for s in SUBS]
for k in ("WW P", "RR P", "WR P", "RW P", "WW V", "RR V", "WR V", "RW V"):
    R = [f["rank " + k] for f in F]
    x[k] = np.array([diag_mean(r) for r in R])
    p = np.array([(1 + (clip_perm_null(r, P) >= diag_mean(r)).sum()) / 10001 for r in R])
    out[k] = dict(p=p.tolist(), below_05=int((p < .05).sum()), holm_below_05=int((np.array(holm(p)) < .05).sum()))
    print(k, "people with own p < 0.05:", out[k]["below_05"], "after Holm:", out[k]["holm_below_05"])
rng = np.random.default_rng(0)
b = rng.integers(0, 20, (20000, 20))
m = {k: x[k][b].mean(1) - .5 for k in x}
c = m["WR P"] / np.sqrt(np.clip(m["WW P"] * m["RR P"], 1e-9, None))
c0 = (x["WR P"].mean() - .5) / np.sqrt((x["WW P"].mean() - .5) * (x["RR P"].mean() - .5))
print("WR relative to sqrt(WW x RR):", round(c0, 3), np.percentile(c, (2.5, 97.5)).round(3))
T = [r for r in json.load(open(RUN / "explore_trace.json")) if r[2] == "constant" and r[3] == 0.1]
sim = np.array([[r[4]["RR"] for r in T if r[0] == s] for s in SUBS]).mean(1)
d = x["RR P"] - sim
print("RR observed minus RR of a simulated trace with the observed WR:", d.mean().round(4), np.round(interval(d), 4), "p", signflip(d))
print("correlation over people WR with WW, RR:", np.corrcoef(x["WR P"], x["WW P"])[0, 1].round(2), np.corrcoef(x["WR P"], x["RR P"])[0, 1].round(2))
json.dump(dict(people=out, ratio=[float(c0), *np.percentile(c, (2.5, 97.5)).tolist()], rr_minus_trace=[float(d.mean()), *interval(d), signflip(d)]), open(RUN / "explore_people.json", "w"), indent=1)
