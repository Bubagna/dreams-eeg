"""Choice of the settings of the linear models: for every (P, f) four other people play the new person, P and fold f are absent. Usage: dev_linear.py OUT.json [bank]"""
import time

from linear import *

out, kind = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "eeg"
assert not out.exists()
out.parent.mkdir(parents=True, exist_ok=True)
people, Y, res, t0 = load_people(), targets(), {}, time.time()
bank = Bank(people, kind)
for P in SUBS:
    for f in range(K):
        acc = {}
        for Q, g in dev_cells(P, f):
            assert Q != P and g != f
            tr, va = videos_except(f, g), np.flatnonzero(FOLD == g)
            O = Others(bank, [s for s in SUBS if s not in (P, Q)], tr, space(Y, tr, DIM, 0.0))
            order = order_of_trials(people[Q], tr, 0)
            for n in SIZES:
                N = New(O, Q, order[:n], va, unlabelled=kind == "eyes")
                for m, L in grid(n).items():
                    for c in L:
                        acc.setdefault(f"{m} {n}", {}).setdefault(str(c), []).append(N.ranks(N.predict(*c, ALPHAS))[:, 0].mean(-1).tolist())
        res[f"{P} {f}"] = {k: {c: np.mean(v, 0).tolist() for c, v in d.items()} for k, d in acc.items()}
        best = {}
        for k, d in res[f"{P} {f}"].items():
            c = max(d, key=lambda c: max(d[c]))
            best[k] = (c, float(ALPHAS[int(np.argmax(d[c]))]), round(max(d[c]), 4))
        res[f"{P} {f}"]["best"] = best
        print(P, f, f"{time.time() - t0:.0f} s", best, flush=True)
        json.dump(res, open(str(out) + ".tmp", "w"))
Path(str(out) + ".tmp").rename(out)
