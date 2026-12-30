"""Control 1 for the networks: noise in place of the held-out videos must leave all inputs, targets and even the trained weights bit-identical."""
from linear import load_people, videos_except
from nets import *

WITH_EYES = len(sys.argv) > 1

people, Y, rng = load_people(), targets(), np.random.default_rng(0)
eyes = {s: Eyes(p, 180) for s, p in people.items()} if WITH_EYES else None
for P, f, n in ((2, 1, 626), (5, 4, 104)):
    tr, va, H = videos_except(f), np.flatnonzero(FOLD == f), []
    order, keep = order_of_trials(people[P], tr, 0), {}
    for noise in (False, True):
        Y2 = Y.copy()
        if noise:
            Y2[va] = rng.standard_normal(Y2[va].shape)
            for s, p in people.items():
                m = p.on(va)
                keep[s] = p.x[m].clone()
                p.x[m] = 30 * torch.randn_like(p.x[m])
        t0 = time.time()
        Z, side = net_space(Y2, tr), Side(people, [s for s in SUBS if s != P], tr, eyes=eyes)
        N = NewNet(people, P, order[:n], va, side)
        t1 = time.time()
        pre = fit(side.pool, Z, 0, steps=300)
        t2 = time.time()
        ad, ze = fit(N.pool, Z, 0, pre, **ADAPT[3]), fit(N.pool, Z, 0, **ZERO[1])
        w = [p.detach().clone() for m in (pre, ad, ze) for p in m.state_dict().values()]
        H.append(([side.pool.x.double().sum(), side.pool.x[::7].clone(), N.pool.x.clone(), side.pool.v.clone(), N.pool.v.clone(), Z[torch.as_tensor(tr, device=DEV)].clone()], w, N.xt.clone()))
        print("prepare", round(t1 - t0, 1), "s | 300 steps on the others", round(t2 - t1, 1), "s | 100 + 300 steps on", n, "trials", round(time.time() - t2, 1), "s", flush=True)
        del side
    for s, v in keep.items():
        people[s].x[people[s].on(va)] = v
    a, b = H
    inputs, weights = all(torch.equal(u, v) for u, v in zip(a[0], b[0])), all(torch.equal(u, v) for u, v in zip(a[1], b[1]))
    print(P, f, n, "inputs identical", inputs, "| trained weights identical", weights, "| test input changed", not torch.equal(a[2], b[2]), flush=True)
    assert inputs and not torch.equal(a[2], b[2])
    if not weights:
        print("largest weight difference", max(float((u.float() - v.float()).abs().max()) for u, v in zip(a[1], b[1])))
print("peak GPU GB", torch.cuda.max_memory_allocated() / 1e9)
