"""Linear models (c) own data and (d) own data plus others, for one new person and one split. Settings are chosen elsewhere and passed in."""
from cross import *

WEIGHTS = (0.001, 0.01, 0.03, 0.1, 0.3, 1.0)
DIM = 128
_f = Path("/srv/projects/DREAMS/data/PAIR/metadata/channels.tsv")
PAIR_NAMES = [r["name"] for r in csv.DictReader(open(_f), delimiter="\t")] if _f.exists() else []


class Eyes:
    """Gaze x, y, pupil, missing samples and gaze speed in bins of 100 ms from -0.1 to 1.0 s."""

    def __init__(self, person, samples=55):
        """samples at 50 Hz from -0.1 s"""
        d = ROOT / f"sub-{person.sub:02}"
        key = {tuple(int(r[k]) for k in ("session", "run", "trial")): i for i, r in enumerate(csv.DictReader(open(d / "eye_trials.csv")))}
        pos = np.array([key.get(tuple(int(a) for a in k), -1) for k in person.key])
        e, m = np.full((len(pos), 3, samples), np.nan), np.load(d / "eye.npy", mmap_mode="r")
        e[pos >= 0] = m[pos[pos >= 0]][:, :, :samples]
        self.e, self.ses, self.has = e, person.ses.cpu().numpy(), torch.as_tensor(pos >= 0, device=DEV)

    def features(self, cal):
        ok, out = np.zeros(len(self.e), bool), np.full_like(self.e, np.nan)
        ok[cal] = True
        ok &= self.has.cpu().numpy()
        for s in range(8):
            i = self.ses == s
            j = ok & i if (ok & i).sum() >= 20 else ok
            med = np.nanmedian(self.e[j], (0, 2), keepdims=True)
            sd = 1.4826 * np.nanmedian(np.abs(self.e[j] - med), (0, 2), keepdims=True)
            out[i] = np.clip((self.e[i] - med) / sd, -10, 10)
        speed = np.minimum(np.sqrt((np.diff(out[:, :2], axis=-1, prepend=out[:, :2, :1]) ** 2).sum(1, keepdims=True)), 5)
        y = np.concatenate([out, np.isnan(out[:, :1]).astype(float), speed], 1).reshape(len(out), 5, -1, 5)
        y = np.where(np.isfinite(y).any(-1), np.nansum(y, -1) / np.maximum(np.isfinite(y).sum(-1), 1), np.nan)
        y = np.clip((y - np.nanmean(y[ok], 0)) / (np.nanstd(y[ok], 0) + 1e-9), -5, 5)
        return torch.as_tensor(np.nan_to_num(y), dtype=torch.float32, device=DEV)


class Bank:
    """Binned EEG of all people for one input. kind: eeg | post | before | eyes | common (channels shared with PAIR, average reference) ; noeyes: regress the eye signals out of the EEG."""

    def __init__(self, people, kind="eeg", noeyes=False):
        self.kind, self.noeyes, self.p, self.pool = kind, noeyes, people, None
        self.names = [c for c in NAMES if c in POST] if kind == "post" else NAMES
        if kind == "common":
            self.names = [c for c in NAMES if c.upper() in PAIR_NAMES]
        ch = torch.tensor([NAMES.index(c) for c in self.names], device=DEV)
        self.x = {s: bins50(p.x, *((-0.1, 0.0) if kind == "before" else (0.0, 1.0)))[:, ch] for s, p in people.items()}
        if kind == "common":
            self.x = {s: x - x.mean(1, keepdim=True) for s, x in self.x.items()}
        self.eyes = {s: Eyes(p) for s, p in people.items()} if kind == "eyes" or noeyes else None

    def person(self, s, cal, stats=None):
        """Normalised trials of person s (all of them), using only the trials `cal` for every statistic."""
        p = self.p[s]
        if self.kind == "eyes":
            return self.eyes[s].features(cal), None
        S = stats or Stats(self.x[s], p.ses, cal)
        z = S.use(self.x[s], p.ses)
        if self.noeyes == "pool":
            return self.without_eyes(s, z), S
        if self.noeyes:
            j = torch.as_tensor(cal, device=DEV)
            j = j[self.eyes[s].has[j]]
            E = self.eyes[s].features(cal).flatten(1)
            C = E[j].T @ E[j] + 0.01 * len(j) * torch.eye(E.shape[1], device=DEV)
            z = z - (E @ torch.linalg.solve(C, E[j].T @ z[j].flatten(1))).reshape(z.shape)
        return z, S


    def without_eyes(self, s, z):
        """Amendment 1: both regressions (single trials, then video means) are fitted on all trials of person s that show videos of `self.pool`, without labels, whatever the amount of calibration."""
        assert self.pool is not None
        p = self.p[s]
        j = torch.where(p.on(self.pool) & self.eyes[s].has)[0]
        return remove_eyes(z, self.eyes[s].features(j.cpu().numpy()), p.video, j)


def remove_eyes(z, E, video, j):
    """z: trials, E: eye signals of the same trials, j: trials used for the two regressions."""
    E, y = E.flatten(1), z.flatten(1)
    I = torch.eye(E.shape[1], device=DEV)
    y = y - E @ torch.linalg.solve(E[j].T @ E[j] + 0.01 * len(j) * I, E[j].T @ (y[j] - y[j].mean(0)))
    ym, c = video_means(y[j], video[j])
    em, _ = video_means(E[j], video[j])
    ym, em = ym[c > 0], em[c > 0]
    me = em.mean(0)
    y = y - (E - me) @ torch.linalg.solve((em - me).T @ (em - me) + 0.001 * len(em) * I, (em - me).T @ (ym - ym.mean(0)))
    return y.reshape(z.shape)


class Others:
    """The pre-training side of one split: every array is computed from trials that show videos of `tr` (or `tr_leak`, only for the demonstration of a leak)."""

    def __init__(self, bank, who, tr, Z, Z_others=None, leak=False):
        """Z_others: other targets for the others only (control 4). leak: allows held-out videos on this side (secondary analysis S3)."""
        self.bank, self.who, self.tr, self.Z, self.leak = bank, who, np.asarray(tr), Z, leak
        self.Zo = Z if Z_others is None else Z_others
        self.X, self.S = {}, {}
        rows = torch.as_tensor(self.tr, device=DEV)
        for s in who:
            cal = torch.where(bank.p[s].on(tr))[0].cpu().numpy()
            z, self.S[s] = bank.person(s, cal)
            m, c = video_means(z[cal], bank.p[s].video[cal])
            assert (c[rows] > 0).all() and int(c.sum()) == len(cal)
            self.X[s] = m[rows]
        self.names, self.nb = bank.names, self.X[who[0]].shape[-1]
        self.R = {"none": {s: None for s in who}}
        self.ref = {}
        if bank.kind in ("eeg", "post", "common"):
            e = {s: self.S[s].erp.float() for s in who}
            self.ref["erp"] = sum(v / v.norm() for v in e.values()) / len(who)
            self.R["erp"] = {s: rotate_to(self.ref["erp"], e[s]) for s in who}
        self.G = {}

    def shared(self):
        """Rotations from the responses to the same videos (secondary analysis S2)."""
        flat = lambda x: x.transpose(0, 1).flatten(1)
        ref = sum(self.X.values()) / len(self.who)
        for _ in range(2):
            self.R["shared"] = {s: rotate_to(flat(ref), flat(x)) for s, x in self.X.items()}
            ref = sum(torch.einsum("cd,vdt->vct", self.R["shared"][s], x) for s, x in self.X.items()) / len(self.who)
        self.ref["shared"] = ref

    def gram(self, align):
        if align not in self.G:
            self.G[align] = [Gram(turn(self.X[s], self.R[align][s]).flatten(1), self.Zo[torch.as_tensor(self.tr, device=DEV)]) for s in self.who]
        return self.G[align]


def turn(x, R):
    return x if R is None else torch.einsum("cd,vdt->vct", R, x)


def scaled(g, e):
    h = object.__new__(Gram)
    h.n, h.A, h.B = g.n, g.A * e[:, None] * e[None], g.B * e[:, None]
    return h


class New:
    """The new person with a given set of calibration trials (may be empty) and the held-out videos."""

    def __init__(self, O, s, cal, va, test_mask=None, unlabelled=False):
        bank, p = O.bank, O.bank.p[s]
        te = p.on(va) & (test_mask if test_mask is not None else True)
        self.te, self.va, self.O, self.n = te, torch.as_tensor(np.sort(va), device=DEV), O, len(cal)
        assert not np.isin(p.t[cal, 3] - 1, va).any() and (O.leak or not np.isin(O.tr, va).any()), "held-out videos in a fit"
        if len(cal):
            z, S = bank.person(s, cal)
        elif unlabelled:
            z, S = bank.person(s, torch.where(te)[0].cpu().numpy())
        elif bank.kind == "eyes" or bank.noeyes is True:
            raise ValueError("eye signals need calibration or unlabelled trials")
        else:
            z, S = bank.person(s, None, GroupStats(list(O.S.values())))
        self.right = torch.searchsorted(self.va, p.video[te])
        self.zt = z[te]
        m, c = video_means(self.zt, self.right, len(self.va))
        self.seen, self.Xt = c > 0, m
        self.R = {"none": None}
        if len(cal):
            v = p.video[cal]
            m, c = video_means(z[cal], v)
            self.rows = torch.where(c > 0)[0]
            self.X = m[self.rows]
            if "erp" in O.ref:
                self.R["erp"] = rotate_to(O.ref["erp"], S.erp.float())
            if "shared" in O.ref:
                pos = {int(a): i for i, a in enumerate(O.tr)}
                k = [i for i, a in enumerate(self.rows.tolist()) if a in pos]
                r = O.ref["shared"][[pos[int(self.rows[i])] for i in k]]
                flat = lambda x: x.transpose(0, 1).flatten(1)
                self.R["shared"] = rotate_to(flat(r), flat(self.X[k]))
        self.G = {}

    def gram(self, align):
        if align not in self.G:
            self.G[align] = Gram(turn(self.X, self.R[align]).flatten(1), self.O.Z[self.rows])
        return self.G[align]

    def predict(self, align, emph, w, alphas, extra=(), own=True):
        """w: weight of the rows of the others, None = own data only. extra: (Gram, weight) pairs. own=False: the calibration trials give
        only means, scales and whitening, their labels are not used. Returns predictions alpha x video x dim and alpha x trial x dim."""
        O = self.O
        align = align if align in O.R else "none"  # inputs without a mean response to align
        e = emphasis(O.names, O.nb, emph) if O.bank.kind != "eyes" else torch.ones(self.zt[0].numel(), device=DEV)
        parts, weights, mx = [], [], 0
        if self.n:
            g = self.gram(align)
            parts, weights, mx = ([scaled(g, e)], [1.0], g.mx) if own else ([], [], g.mx)
        if w is not None:
            parts += [scaled(g, e) for g in O.gram(align)]
            weights += [w if self.n and own else 1.0] * len(O.who)
        for g, u in extra:
            parts, weights = parts + [scaled(g, e)], weights + [u]
        W = ridge(parts, weights, alphas)
        f = lambda x: ((turn(x, self.R[align]).flatten(1) - mx) * e)[None] @ W
        return f(self.Xt), f(self.zt)

    def ranks(self, preds):
        """Ranks per held-out video: averaged presentations, one presentation (mean over trials), candidates of the same quarter. alpha x video each; NaN if a video has no trial."""
        a, one = preds
        C, n = self.O.Z[self.va], len(self.va)
        r = score(a, C, torch.arange(n, device=DEV))
        s = score(one, C, self.right)
        c = torch.bincount(self.right, minlength=n)
        s = torch.stack([torch.zeros(n, device=DEV).index_add_(0, self.right, v) for v in s]) / c
        q = quarter_rank(a, C, self.va)
        r[:, ~self.seen], q[:, ~self.seen] = float("nan"), float("nan")
        return torch.stack([r, s, q], 1)


def quarter_rank(pred, C, va):
    out = torch.zeros(pred.shape[:-1], device=DEV)
    for k in range(4):
        i = torch.where(va // 250 == k)[0]
        out[..., i] = score(pred[..., i, :], C[i], torch.arange(len(i), device=DEV))
    return out


def grid(n):
    """Settings tried for (c) and (d) at n calibration trials; alpha is always tried in full."""
    c = [("none", e, None) for e in (0, 1)] if n else []
    d = [(a, e, w) for a in ("none", "erp") for e in (0, 1) for w in WEIGHTS] if n else [("none", e, 1.0) for e in (0, 1)]
    return {"c": c, "d": d}


def load_people(subs=SUBS):
    return {s: Person(s) for s in subs}


def dev_cells(P, f, four=True):
    """Pseudo-new people and folds used to choose the settings of (P, f). The first two are the ones of the networks."""
    o = [s for s in SUBS if s != P]
    c = [(o[f], (f + 1) % 5), (o[(f + 2) % 5], (f + 3) % 5), (o[(f + 1) % 5], (f + 2) % 5), (o[(f + 3) % 5], (f + 4) % 5)]
    return c if four else c[:2]


def videos_except(*fs):
    return np.flatnonzero(~np.isin(FOLD, fs))
