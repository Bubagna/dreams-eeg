"""Networks: (a) from zero on the calibration trials, (b) pre-trained on the others and adapted. Architecture and loss are those of eeg_moments/net.py ("fine", z-scored input, averages of 1-6 trials)."""
import copy
import time

from cross import *
from linear import Eyes, quarter_rank, remove_eyes
from net import FROZEN, TimedEncoder, te

BASE, AVG = dict(FROZEN), 6
STRONG = dict(drop=0.7, chan_drop=0.3, noise=0.3)
PRE = (1000, 3000)
ZERO = [dict(steps=s, **r) for r in ({}, STRONG) for s in (100, 300, 750)] + [dict(steps=2000)]  # the last one: amendment 3
ADAPT = [dict(lr=l, steps=s) for l in (1e-4, 3e-4, 1e-3) for s in (100, 400)]
NET_SIZES = (104, 626, 2504)  # amounts tried when choosing the settings
torch.backends.cudnn.benchmark = False


class Pool:
    """Normalised trials of one or more people, on the device, with the groups (same person, same video) that may be averaged."""

    def __init__(self, xs, videos):
        self.x = torch.cat(xs).half()  # values are clipped at 5
        self.v = torch.cat(videos)
        g = torch.cat([v + 1000 * i for i, v in enumerate(videos)])
        self.g = torch.unique(g, return_inverse=True)[1]
        self.order = torch.argsort(self.g, stable=True)
        self.count = torch.bincount(self.g)
        self.first = torch.cumsum(self.count, 0) - self.count


def fit(pool, Z, seed, start=None, **o):
    """start: network to adapt (its weights and running means are copied), None = random start."""
    c = {**BASE, **o}
    c["warmup"] = min(c["warmup"], c["steps"] // 4)
    torch.manual_seed(seed)
    gen = torch.Generator(DEV).manual_seed(seed)
    if start is None:
        model = TimedEncoder(c, pool.x.shape[1], "fine").to(DEV)
    else:
        model = copy.deepcopy(start)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"], fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / c["warmup"], 0.5 * (1 + np.cos(np.pi * s / c["steps"]))))
    model.train()
    for _ in range(c["steps"]):
        i = torch.randint(len(pool.x), (min(c["batch"], len(pool.x)),), generator=gen, device=DEV)
        g, v = pool.g[i], pool.v[i]
        m = torch.randint(1, AVG + 1, (len(i), 1), generator=gen, device=DEV)
        extra = pool.order[pool.first[g][:, None] + (torch.rand(len(i), AVG, generator=gen, device=DEV) * pool.count[g][:, None]).long()]
        extra[:, 0] = i
        # mean of the first m trials; rows sorted by m so that only the trials that count are read
        s = torch.argsort(m[:, 0], descending=True, stable=True)
        extra, v, m = extra[s], v[s], m[s]
        x = pool.x[extra[:, 0]].float()
        for k in range(1, AVG):
            r = int((m > k).sum())
            x[:r] += pool.x[extra[:r, k]]
        x /= m[:, :, None]
        with torch.autocast(DEV, dtype=torch.bfloat16):
            p = model(x)
        p = p.float()
        loss = te.contrastive(p.mean(1), Z[v], v[:, None] != v[None], c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    assert bool(torch.isfinite(loss)), "loss is not finite"
    return model.eval()


@torch.no_grad()
def outputs(model, x):
    return unit(torch.cat([model(b).mean(1) for b in x.split(1024)]))


def cut(x, before=False):
    """0-3.5 s; before: only the 100 ms before the onset, the rest is zero (control 3)."""
    if not before:
        return x[:, :, 10:360]
    y = torch.zeros(len(x), x.shape[1], 350, device=DEV)
    y[:, :, :10] = x[:, :, :10]
    return y


class Side:
    """Normalised input of the others for one split."""

    def __init__(self, people, who, tr, before=False, eyes=None):
        """eyes: person -> Eyes(180 samples), to regress the eye signals out (amendment 1)"""
        xs, vs, self.S, self.tr, self.before, self.eyes = [], [], [], tr, before, eyes
        for s in who:
            p = people[s]
            cal = torch.where(p.on(tr))[0]
            x = cut(p.x[cal], before)
            S = Stats(x, p.ses[cal], torch.arange(len(cal), device=DEV))
            x = S.use(x, p.ses[cal])
            if eyes:
                has = eyes[s].has[cal]
                x = remove_eyes(x, eyes[s].features(cal[has].cpu().numpy())[cal], p.video[cal], torch.where(has)[0])
            xs.append(x)
            vs.append(p.video[cal])
            self.S.append(S)
        self.pool = Pool(xs, vs)


class NewNet:
    def __init__(self, people, s, cal, va, side, before=False):
        p = people[s]
        te_ = p.on(va)
        assert not np.isin(p.t[cal, 3] - 1, va).any() and not np.isin(side.tr, va).any() and not np.isin(side.pool.v.cpu().numpy(), va).any(), "held-out videos in a fit"
        self.va = torch.as_tensor(np.sort(va), device=DEV)
        cal = torch.as_tensor(np.asarray(cal, int), device=DEV)
        if len(cal):
            x = cut(p.x[cal], before)
            S = Stats(x, p.ses[cal], torch.arange(len(cal), device=DEV))
        else:
            S = GroupStats(side.S)
        if side.eyes:  # both regressions on all trials of the calibration videos, no labels
            e = side.eyes[s]
            i = torch.where(p.on(side.tr) & e.has)[0]
            use = torch.cat([i, cal, torch.where(te_)[0]])
            z = remove_eyes(S.use(cut(p.x[use]), p.ses[use]), e.features(i.cpu().numpy())[use], p.video[use], torch.arange(len(i), device=DEV))
            xc, self.xt = z[len(i):len(i) + len(cal)], z[len(i) + len(cal):]
        else:
            xc = S.use(x, p.ses[cal]) if len(cal) else None
            self.xt = S.use(cut(p.x[te_], before), p.ses[te_])
        if len(cal):
            self.pool = Pool([xc], [p.video[cal]])
        self.right = torch.searchsorted(self.va, p.video[te_])

    def predict(self, model):
        return outputs(model, self.xt)

    def ranks(self, one, Z):
        """one: trial x dim. Same three measures as in linear.py."""
        C, n = Z[self.va], len(self.va)
        a, c = video_means(one, self.right, n)
        s = torch.zeros(n, device=DEV).index_add_(0, self.right, score(one, C, self.right)) / c
        out = torch.stack([score(a, C, torch.arange(n, device=DEV)), s, quarter_rank(a, C, self.va)])
        out[:, c == 0] = float("nan")
        return out


def net_space(Y, tr):
    return space(Y, tr, BASE["dim"], BASE["power"])
