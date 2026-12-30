"""Choice of the settings of the networks, one seed: two pseudo-new people per (P, f), P and fold f absent. Can be restarted. Usage: dev_nets.py OUT.json [first]"""
from linear import dev_cells, load_people, videos_except
from nets import *

out = Path(sys.argv[1])
res = json.load(open(out)) if out.exists() else {}
people, Y, t0 = load_people(), targets(), time.time()
for P in SUBS:
    for f in range(K):
        if f"{P} {f}" in res:
            continue
        acc, add = {}, lambda k, c, v: acc.setdefault(k, {}).setdefault(c, []).append(float(v[0].mean()))
        for Q, g in dev_cells(P, f, four=False):
            assert Q != P and g != f
            tr, va = videos_except(f, g), np.flatnonzero(FOLD == g)
            Z, side = net_space(Y, tr), Side(people, [s for s in SUBS if s not in (P, Q)], tr)
            start = {s: fit(side.pool, Z, 0, steps=s) for s in PRE}
            t1 = time.time()
            order = order_of_trials(people[Q], tr, 0)
            N = NewNet(people, Q, order[:0], va, side)
            for s in PRE:
                add("b 0", str(s), N.ranks(N.predict(start[s]), Z))
            for n in NET_SIZES:
                N = NewNet(people, Q, order[:n], va, side)
                for i, o in enumerate(ZERO):
                    if i == 6 and n == NET_SIZES[0]:
                        continue  # 104 trials do not profit from more steps, amendment 3
                    add(f"a {n}", str(i), N.ranks(N.predict(fit(N.pool, Z, 0, **o)), Z))
                for s in PRE:
                    for i, o in enumerate(ADAPT):
                        add(f"b {n}", f"{s} {i}", N.ranks(N.predict(fit(N.pool, Z, 0, start[s], **o)), Z))
            print("   cell", Q, g, f"pre-training until {t1 - t0:.0f} s, all until {time.time() - t0:.0f} s", flush=True)
        res[f"{P} {f}"] = {k: {c: float(np.mean(v)) for c, v in d.items()} for k, d in acc.items()}
        print(P, f, f"{time.time() - t0:.0f} s", {k: {c: round(v, 3) for c, v in d.items()} for k, d in res[f"{P} {f}"].items()}, flush=True)
        json.dump(res, open(str(out) + ".tmp", "w"))
        Path(str(out) + ".tmp").rename(out)
