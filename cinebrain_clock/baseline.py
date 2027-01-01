"""No EEG: how far does the position in the episode go, under the scores of this study? Run before the protocol is frozen."""
import numpy as np

from base import NC, S9, frames, line, report, save
from ridge import Space, position_hat

F = {e: frames(e) for e in S9}
res = {}
for depos in (False, True):
    for smooth in (False, True):
        for d in (8, 32, 128):
            S = []
            for o in S9:
                tr = [e for e in S9 if e != o]
                sp = Space([F[e] for e in tr], depos=depos)
                Y = {e: sp(F[e], d).mean(1) for e in S9}
                p = np.mean([Y[e] for e in tr], 0)
                if smooth:
                    p = position_hat() @ p
                u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
                S.append(u(p) @ u(Y[o]).T)
            r = report(np.array(S)[None])
            name = f"position only, depos {depos}, smooth {smooth}, dim {d}"
            res[name] = r
            print(line(name, r), flush=True)
save("baseline.json", res)
