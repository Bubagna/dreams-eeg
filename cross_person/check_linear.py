"""Control 1 for the linear models: noise in place of the held-out videos (EEG of everybody and targets) must leave every fitted array bit-identical."""
from linear import *

torch.use_deterministic_algorithms(True)  # index_add_ on the GPU sums in a random order otherwise

people, Y = load_people(), targets()
rng = np.random.default_rng(0)
for P, f, n in ((1, 0, 104), (4, 2, 1252), (6, 3, 99999), (3, 1, 0)):
    tr, va = videos_except(f), np.flatnonzero(FOLD == f)
    order, keep, H = order_of_trials(people[P], tr, 0), {}, []
    for noise in (False, True):
        Y2 = Y.copy()
        if noise:
            Y2[va] = rng.standard_normal(Y2[va].shape)
            for s, p in people.items():
                m = p.on(va)
                keep[s] = p.x[m].clone()
                p.x[m] = 30 * torch.randn_like(p.x[m])
        for kw in ({}, {"noeyes": True}, {"noeyes": "pool"}) if n else ({}, {"noeyes": "pool"}):
            bank = Bank(people, **kw)
            bank.pool = tr
            O = Others(bank, [s for s in SUBS if s != P], tr, space(Y2, tr, DIM, 0.0))
            O.shared()
            N = New(O, P, order[:n], va)
            h = [g.A for g in O.gram("none") + O.gram("erp") + O.gram("shared")] + [g.B for g in O.gram("none") + O.gram("erp")]
            if n:
                h += [N.gram(a).A for a in ("none", "erp", "shared")] + [N.gram(a).B for a in ("none", "erp", "shared")] + [N.gram("none").mx]
            H.append((noise, str(kw), [v.clone() for v in h], N.Xt.clone()))
    for s, v in keep.items():
        people[s].x[people[s].on(va)] = v
    k = len(H) // 2
    for a, b in zip(H[:k], H[k:]):
        same = all(torch.equal(u, v) for u, v in zip(a[2], b[2]))
        if not same:
            print([i for i, (u, v) in enumerate(zip(a[2], b[2])) if not torch.equal(u, v)], [float((u - v).abs().max()) for u, v in zip(a[2], b[2])][:40])
        print(P, f, n, a[1], "fitted arrays identical:", same, len(a[2]), "| test features changed:", not torch.equal(a[3], b[3]), flush=True)
        assert same and not torch.equal(a[3], b[3])
