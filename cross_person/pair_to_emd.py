"""P2: does PAIR as a third group help model (d) on EEG Moments? 60 common channels. Usage: pair_to_emd.py dev | final"""
import time

from linear import *

U, SZ = (0.001, 0.01, 0.1, 1.0), SIZES[:5]
DATA, FEAT = Path("/srv/projects/DREAMS/data/PAIR"), Path.home() / "dreams/runs/pair_transfer/features"
people, Y, t0 = load_people(), targets(), time.time()
bank = Bank(people, "common")
CLS = np.array([int(r["semantic_20class_1based"]) - 1 for r in csv.DictReader(open(DATA / "metadata/stimulus_labels.csv"))])
TEXT = np.load(RUN / "pair_class_text.npy").astype(np.float64)
pick = [PAIR_NAMES.index(c.upper()) for c in bank.names]
print(len(pick), "common channels", bank.names, flush=True)


def pair_means():
    """clip x channel x bin, one per PAIR participant"""
    out = []
    for s in range(1, 21):
        x = []
        for r in (1, 2, 3):
            w = np.load(DATA / f"watch_cleaned/sub-{s:03}_recording-{r:02}.npy").reshape(250, 62, 400)[:, pick, :200]
            good = np.load(FEAT / f"{s:02}_{r}.npz")["good"][pick]
            w = (w - w[:, good].mean(1, keepdims=True)) * good[:, None]
            x.append(w.reshape(250, len(pick), 20, 10).mean(-1))
        x = torch.as_tensor(np.concatenate(x) * 1e6, dtype=torch.float32, device=DEV)
        ses = torch.arange(3, device=DEV).repeat_interleave(250)
        S = Stats(x, ses, np.arange(750))
        out.append(S.use(x, ses).reshape(3, *x[:250].shape).mean(0))
    return out


PX = pair_means()


def pair_gram(tr):
    """The class vectors go through the same projection as the EEG Moments targets."""
    Z = torch.as_tensor(Space(Y[tr], DIM, 0.0)(TEXT[CLS]), dtype=torch.float32, device=DEV)
    G = [Gram(x.flatten(1), Z) for x in PX]
    g = object.__new__(Gram)
    g.A, g.B, g.n = sum(a.A for a in G), sum(a.B for a in G), sum(a.n for a in G)
    return g


def mode_dev():
    res = {}
    for P in SUBS:
        for f in range(K):
            acc = {}
            for Q, g in dev_cells(P, f):
                tr, va = videos_except(f, g), np.flatnonzero(FOLD == g)
                O, pg = Others(bank, [s for s in SUBS if s not in (P, Q)], tr, space(Y, tr, DIM, 0.0)), pair_gram(tr)
                order = order_of_trials(people[Q], tr, 0)
                for n in SZ:
                    N = New(O, Q, order[:n], va)
                    for c in grid(n)["d"]:
                        acc.setdefault(f"d {n}", {}).setdefault(str(c), []).append(N.ranks(N.predict(*c, ALPHAS))[:, 0].mean(-1).tolist())
                        if c[0] == "none":
                            for u in U:
                                acc.setdefault(f"p {n}", {}).setdefault(str((*c, u)), []).append(N.ranks(N.predict(*c, ALPHAS, extra=[(pg, u)]))[:, 0].mean(-1).tolist())
            r = {k: {c: np.mean(v, 0).tolist() for c, v in d.items()} for k, d in acc.items()}
            best = {}
            for k, d in r.items():
                c = max(d, key=lambda c: max(d[c]))
                best[k] = (c, float(ALPHAS[int(np.argmax(d[c]))]), round(max(d[c]), 4))
            res[f"{P} {f}"] = {"best": best}
            print(P, f, f"{time.time() - t0:.0f} s", best, flush=True)
    json.dump(res, open(RUN / "dev_pair_to_emd.json", "w"), indent=1)


def mode_final():
    S = json.load(open(RUN / "dev_pair_to_emd.json"))
    R = np.full((3, 6, len(SZ), 5, 3, N_TRAIN), np.nan, np.float32)  # d; d with PAIR; PAIR alone (0 minutes, no EEG Moments person)
    for P in SUBS:
        for f in range(K):
            tr, va = videos_except(f), np.flatnonzero(FOLD == f)
            O, pg = Others(bank, [s for s in SUBS if s != P], tr, space(Y, tr, DIM, 0.0)), pair_gram(tr)
            for d in range(5):
                order = order_of_trials(people[P], tr, d)
                for i, n in enumerate(SZ):
                    if d and n == 0:
                        continue
                    N = New(O, P, order[:n], va)
                    c, a, _ = S[f"{P} {f}"]["best"][f"d {n}"]
                    R[0, P - 1, i, d][:, np.sort(va)] = N.ranks(N.predict(*eval(c), [a]))[0].cpu().numpy()
                    c, a, _ = S[f"{P} {f}"]["best"][f"p {n}"]
                    *c, u = eval(c)
                    R[1, P - 1, i, d][:, np.sort(va)] = N.ranks(N.predict(*c, [a], extra=[(pg, u)]))[0].cpu().numpy()
                    if n == 0:
                        R[2, P - 1, i, d][:, np.sort(va)] = N.ranks(N.predict("none", c[1], None, [a], extra=[(pg, 1.0)]))[0].cpu().numpy()
    np.savez_compressed(RUN / "linear/pair_to_emd.npz", ranks=R, sizes=SZ)
    print("saved", f"{time.time() - t0:.0f} s")


globals()["mode_" + sys.argv[1]]()
