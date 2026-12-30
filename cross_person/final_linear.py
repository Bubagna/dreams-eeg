"""Linear models with the settings chosen by dev_linear.py. Usage: final_linear.py JOB...   Every job writes RUN/linear/<job>.npz once.

ranks: model x person x amount x draw x measure (averaged, one presentation, same quarter) x video
"""
import time

from linear import *

SET = json.load(open(RUN / "dev_linear.json"))
OUT = RUN / "linear"
OUT.mkdir(exist_ok=True)
DRAWS = 10
JOBS = {  # name: bank options, target mode, amounts, number of draws, models
    "true": ({}, "true", SIZES, DRAWS, "cd"),
    "broken": ({}, "broken", SIZES, 3, "cd"),
    "wrong": ({}, "wrong", SIZES, 3, "d"),
    "before": ({"kind": "before"}, "true", SIZES, 3, "cd"),
    "post": ({"kind": "post"}, "true", SIZES, 5, "cd"),
    "noeyes": ({"noeyes": True}, "true", SIZES[3:], 5, "cd"),
    "noeyes_pool": ({"noeyes": "pool"}, "true", SIZES, 5, "cd"),
    "eyes": ({"kind": "eyes"}, "true", SIZES, 5, "cd"),
    "shared": ({}, "shared", SIZES[1:], 5, "d"),
    "leak": ({}, "leak", SIZES, 3, "d"),
    "unlabelled": ({}, "unlabelled", (0,), 1, "d"),
}


def setting(P, f, m, n, S=None):
    c, a, _ = (S or SET)[f"{P} {f}"]["best"][f"{m} {n}"]
    return (*eval(c), [a])


def run(job, people):
    dst = OUT / f"{job}.npz"
    if dst.exists():
        return
    bank_opt, mode, sizes, draws, models = JOBS[job]
    S = json.load(open(RUN / "dev_linear_eyes.json")) if job == "eyes" else SET
    Y, bank, t0 = targets(4242 if mode == "broken" else None), Bank(people, **bank_opt), time.time()
    R = np.full((len(models), 6, len(sizes), draws, 3, N_TRAIN), np.nan, np.float32)
    for P in SUBS:
        for f in range(K):
            tr, va = videos_except(f), np.flatnonzero(FOLD == f)
            Z = space(Y, tr, DIM, 0.0)
            bank.pool = tr
            kw = {}
            if mode == "wrong":
                kw["Z_others"] = Z[torch.as_tensor(permutation(777), device=DEV)]
            if mode == "leak":
                kw["leak"] = True
            O = Others(bank, [s for s in SUBS if s != P], np.arange(N_TRAIN) if mode == "leak" else tr, Z, **kw)
            if mode == "shared":
                O.shared()
            for d in range(draws):
                order = order_of_trials(people[P], tr, d)
                for i, n in enumerate(sizes):
                    if d and n in (0, SIZES[-1]):
                        continue  # nothing is drawn
                    N = New(O, P, order[:n], va, unlabelled=mode == "unlabelled" or bank.kind == "eyes")
                    for j, m in enumerate(models):
                        if m == "c" and n == 0:
                            continue
                        al, e, w, a = setting(P, f, m, n, S)
                        r = N.ranks(N.predict("shared" if mode == "shared" else al, e, w, a))[0]
                        R[j, P - 1, i, d][:, np.sort(va)] = r.cpu().numpy()
        if job != "true":  # the true pairs are read by summarise.py only
            print(job, P, f"{time.time() - t0:.0f} s", {m: np.round(np.nanmean(R[j, P - 1, :, :, 0], (1, 2)), 3).tolist() for j, m in enumerate(models)}, flush=True)
    np.savez_compressed(dst, ranks=R, models=list(models), sizes=sizes, fold=FOLD)
    print(job, "saved", f"{time.time() - t0:.0f} s", flush=True)


def broken_many(people):
    """Control 2 with 20 different permutations, one draw: level and spread of chance for the group mean."""
    dst = OUT / "broken_many.npz"
    if dst.exists():
        return
    bank, sizes = Bank(people), (0, 104, 626, 1252)
    R = np.full((2, 20, 6, len(sizes)), np.nan)
    acc = np.full((2, 20, 6, len(sizes), N_TRAIN), np.nan, np.float32)
    for k in range(20):
        Y = targets(5000 + k)
        for P in SUBS:
            for f in range(K):
                tr, va = videos_except(f), np.flatnonzero(FOLD == f)
                O = Others(bank, [s for s in SUBS if s != P], tr, space(Y, tr, DIM, 0.0))
                order = order_of_trials(people[P], tr, 0)
                for i, n in enumerate(sizes):
                    N = New(O, P, order[:n], va)
                    for j, m in enumerate("cd"):
                        if n or m == "d":
                            al, e, w, a = setting(P, f, m, n)
                            acc[j, k, P - 1, i, np.sort(va)] = N.ranks(N.predict(al, e, w, a))[0, 0].cpu().numpy()
    R = np.nanmean(acc, -1)
    g = R.mean(2)  # model x permutation x amount
    np.savez_compressed(dst, person=R, sizes=sizes)
    print("broken_many c, d: mean", np.nanmean(g, 1).round(4).tolist(), "SD of the group mean", np.nanstd(g, 1, ddof=1).round(4).tolist(), "d-c mean", (g[1] - g[0]).mean(0).round(4).tolist(), "SD", (g[1] - g[0]).std(0, ddof=1).round(4).tolist(), flush=True)


def other_day(people):
    """S5: calibration in sessions 1-4, test on the held-out videos in sessions 1-4 or in 5-8."""
    dst = OUT / "other_day.npz"
    if dst.exists():
        return
    Y, bank, sizes = targets(), Bank(people), SIZES[1:5]
    R = np.full((2, 6, len(sizes), 5, 2, 3, N_TRAIN), np.nan, np.float32)
    for P in SUBS:
        for f in range(K):
            tr, va = videos_except(f), np.flatnonzero(FOLD == f)
            O = Others(bank, [s for s in SUBS if s != P], tr, space(Y, tr, DIM, 0.0))
            for d in range(5):
                order = order_of_trials(people[P], tr, d, sessions=(1, 2, 3, 4))
                for i, n in enumerate(sizes):
                    for q, mask in enumerate((people[P].ses < 4, people[P].ses >= 4)):
                        N = New(O, P, order[:n], va, test_mask=mask)
                        for j, m in enumerate("cd"):
                            al, e, w, a = setting(P, f, m, n)
                            R[j, P - 1, i, d, q][:, np.sort(va)] = N.ranks(N.predict(al, e, w, a))[0].cpu().numpy()
    np.savez_compressed(dst, ranks=R, sizes=sizes)
    print("other_day saved", flush=True)


def stats_only(people):
    """Amendment 2, exploratory: the calibration trials of the new person are used for the normalisation only, the decoder comes from the others (settings of 0 minutes)."""
    dst = OUT / "stats_only.npz"
    if dst.exists():
        return
    Y, bank = targets(), Bank(people)
    R = np.full((1, 6, len(SIZES), DRAWS, 3, N_TRAIN), np.nan, np.float32)
    for P in SUBS:
        for f in range(K):
            tr, va = videos_except(f), np.flatnonzero(FOLD == f)
            O = Others(bank, [s for s in SUBS if s != P], tr, space(Y, tr, DIM, 0.0))
            al, e, w, a = setting(P, f, "d", 0)
            for d in range(DRAWS):
                order = order_of_trials(people[P], tr, d)
                for i, n in enumerate(SIZES):
                    if n and not (d and n == SIZES[-1]):
                        N = New(O, P, order[:n], va)
                        R[0, P - 1, i, d][:, np.sort(va)] = N.ranks(N.predict(al, e, 1.0, a, own=False))[0].cpu().numpy()
    np.savez_compressed(dst, ranks=R, sizes=SIZES)
    print("stats_only saved", np.nanmean(R, (0, 1, 3, 5))[:, 0].round(4).tolist(), flush=True)


def new_videos(people):
    """S4: 313 calibration trials on videos the others also saw, or on videos they did not see. The others keep 400 videos."""
    dst = OUT / "new_videos.npz"
    if dst.exists():
        return
    Y, bank, n = targets(), Bank(people), 313
    R = np.full((3, 6, 5, 3, N_TRAIN), np.nan, np.float32)  # c on B; d with calibration on A (seen by the others); d on B (new)
    for P in SUBS:
        for f in range(K):
            tr, va = videos_except(f), np.flatnonzero(FOLD == f)
            Z = space(Y, tr, DIM, 0.0)
            for d in range(5):
                rng = np.random.default_rng([d, f])
                A = np.sort(np.concatenate([rng.permutation(tr[tr // 250 == q])[:100] for q in range(4)]))
                B = np.setdiff1d(tr, A)
                O = Others(bank, [s for s in SUBS if s != P], A, Z)
                for j, (m, half) in enumerate((("c", B), ("d", A), ("d", B))):
                    N = New(O, P, order_of_trials(people[P], half, d)[:n], va)
                    al, e, w, a = setting(P, f, m, n)
                    R[j, P - 1, d][:, np.sort(va)] = N.ranks(N.predict(al, e, w, a))[0].cpu().numpy()
    np.savez_compressed(dst, ranks=R)
    print("new_videos saved", flush=True)


def number_of_others(people):
    """S6: 1-5 others, five cyclic subsets per count; the total weight of the others stays that of five people."""
    dst = OUT / "number_of_others.npz"
    if dst.exists():
        return
    Y, bank, sizes = targets(), Bank(people), (0, 104, 626)
    R = np.full((5, 6, len(sizes), 5, 3, N_TRAIN), np.nan, np.float32)
    for P in SUBS:
        o = [s for s in SUBS if s != P]
        for f in range(K):
            tr, va = videos_except(f), np.flatnonzero(FOLD == f)
            Z = space(Y, tr, DIM, 0.0)
            for k in range(1, 6):
                for d in range(5 if k < 5 else 1):
                    O = Others(bank, [o[(d + i) % 5] for i in range(k)], tr, Z)
                    order = order_of_trials(people[P], tr, d)
                    for i, n in enumerate(sizes):
                        al, e, w, a = setting(P, f, "d", n)
                        N = New(O, P, order[:n], va)
                        R[k - 1, P - 1, i, d][:, np.sort(va)] = N.ranks(N.predict(al, e, w * 5 / k, a))[0].cpu().numpy()
    np.savez_compressed(dst, ranks=R, sizes=sizes)
    print("number_of_others saved", flush=True)


if __name__ == "__main__":
    people = load_people()
    for job in sys.argv[1:]:
        globals()[job](people) if job in ("broken_many", "stats_only", "other_day", "new_videos", "number_of_others") else run(job, people)
