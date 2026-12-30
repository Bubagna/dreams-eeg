"""Networks (a) and (b) with the settings chosen by dev_nets.py. Usage: final_nets.py JOB...   One file per (job, person, fold) in RUN/nets, so that it can be restarted.

ranks: model x amount x draw x [three single seeds, ensemble] x measure x held-out video
"""
from linear import load_people, videos_except
from nets import *

SET, OUT = json.load(open(RUN / "dev_nets.json")), RUN / "nets"
OUT.mkdir(exist_ok=True)
JOBS = {  # target mode, amounts, draws, seeds, input before the onset only, folds
    "true": ("true", SIZES, 2, 3, False, range(K)),
    "broken": ("broken", (0, 104, 626, 99999), 1, 1, False, (0, 1)),
    "wrong": ("wrong", (0, 104, 626), 1, 3, False, (0, 1)),
    "before": ("true", (0, 626, 99999), 1, 1, True, (0, 1)),
    "noeyes": ("true", (0, 104, 626), 1, 3, False, (0, 1)),
}


def chosen(P, f):
    """Length of the pre-training: best mean over the amounts of the best adaptation. Then the settings of (a) and (b) for every amount."""
    r = SET[f"{P} {f}"]
    best_of = lambda s, n: max(r[f"b {n}"][f"{s} {i}"] for i in range(len(ADAPT)))
    pre = max(PRE, key=lambda s: np.mean([best_of(s, n) for n in NET_SIZES]))
    curve = {}
    for m, name in (("a", lambda i: str(i)), ("b", lambda i: f"{pre} {i}")):
        v = {n: np.array([r[f"{m} {n}"].get(name(i), 0) for i in range(7 if m == "a" else 6)]) for n in NET_SIZES}
        v |= {313: (v[104] + v[626]) / 2, 1252: (v[626] + v[2504]) / 2, SIZES[-1]: v[2504]}
        curve[m] = {n: int(x.argmax()) for n, x in v.items()}
    return pre, curve


if __name__ == "__main__":
    people, t0 = load_people(), time.time()
    for job in sys.argv[1:]:
        mode, sizes, draws, seeds, before, fs = JOBS[job]
        eyes = {s: Eyes(p, 180) for s, p in people.items()} if job == "noeyes" else None
        Y = targets(4242 if mode == "broken" else None)
        for P in SUBS:
            for f in fs:
                dst = OUT / f"{job}_{P}_{f}.npz"
                if dst.exists():
                    continue
                pre, cfg = chosen(P, f)
                tr, va = videos_except(f), np.flatnonzero(FOLD == f)
                Z, side = net_space(Y, tr), Side(people, [s for s in SUBS if s != P], tr, before, eyes)
                Zo = Z[torch.as_tensor(permutation(777), device=DEV)] if mode == "wrong" else Z
                start = [fit(side.pool, Zo, s, steps=pre) for s in range(seeds)]
                R = np.full((2, len(sizes), draws, 4, 3, len(va)), np.nan, np.float32)

                def put(j, i, d, N, models):
                    p = [N.predict(m) for m in models]
                    for s, q in enumerate(p):
                        R[j, i, d, s] = N.ranks(q, Z).cpu().numpy()
                    R[j, i, d, 3] = N.ranks(torch.stack(p).mean(0), Z).cpu().numpy()

                for d in range(draws):
                    order = order_of_trials(people[P], tr, d)
                    for i, n in enumerate(sizes):
                        if d and n in (0, 2504, SIZES[-1]):
                            continue
                        N = NewNet(people, P, order[:n], va, side, before)
                        if n == 0:
                            put(1, i, d, N, start)
                            continue
                        if mode != "wrong":
                            put(0, i, d, N, [fit(N.pool, Z, 100 * d + s, **ZERO[cfg["a"][n]]) for s in range(seeds)])
                        put(1, i, d, N, [fit(N.pool, Z, 100 * d + s, start[s], **ADAPT[cfg["b"][n]]) for s in range(seeds)])
                np.savez_compressed(str(dst) + ".tmp.npz", ranks=R, sizes=sizes, videos=np.sort(va), pre=pre, settings=json.dumps(cfg))
                Path(str(dst) + ".tmp.npz").rename(dst)
                note = "" if job == "true" else str(np.nanmean(R[:, :, :, 3, 0], (2, 3)).round(3).tolist())  # true pairs are read by summarise.py only
                print(job, P, f, f"{time.time() - t0:.0f} s", "pre", pre, note, flush=True)
                del side
