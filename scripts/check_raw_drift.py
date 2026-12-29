"""Season 7: does a playback clock that runs at another speed, or starts elsewhere, explain the missing audio tracking?

The envelope decoded with the season 9 decoder is compared with the episode's own audio for every start offset within
15 s and every linear drift from -6 to +6 s over the 18 minutes, plus frame-rate conversions. Season 9 is the control.
"""
exec(open("scripts/check_raw_audio.py").read().split('for name, group in (("season 9 (control)"')[0])

t = np.arange(T) / FS
drifts = np.round(np.arange(-6, 6.01, 0.2), 2)
speeds = {"25/24": 25 / 24, "24/25": 24 / 25, "25/23.976": 25 / 23.976, "23.976/25": 23.976 / 25}
rates = [(f"{d:+.1f} s", 1 + d / 1080) for d in drifts] + list(speeds.items())
D = {e: z(decode_e) for e, decode_e in ((e, fit([f for f in S9 if f != e], S0) @ lagged(X[e], 0)) for e in S7 + S9)}


def scan(e):
    """z[rate, offset]: video time v is read at EEG time offset + rate * v"""
    out = []
    for _, r in rates:
        warped = np.interp(t * r, t, D[e], right=0)
        c = np.fft.irfft(np.fft.rfft(warped) * np.conj(np.fft.rfft(Y[e])), n=T) / T
        out.append(c[k % T] / c.std())
    return np.array(out)


for name, group in (("season 9 (control)", S9), ("season 7", S7)):
    Z = {e: scan(e) for e in group}
    P = sum(Z.values()) / np.sqrt(len(group))
    top = np.dstack(np.unravel_index(np.argsort(P, axis=None)[::-1][:1], P.shape))[0][0]
    away = np.abs(k - k[top[1]]) > 100
    print(f"== {name}: pooled best z {P.max():.1f} at rate {rates[top[0]][0]}, offset {k[top[1]] / FS:+.2f} s; best more than 2 s away {P[:, away].max():.1f}; tests {P.size}")
    for e in group:
        i, j = np.unravel_index(Z[e].argmax(), Z[e].shape)
        n = len(drifts) // 2
        print(f"  {EPISODES[e]}: best z {Z[e].max():.1f} at rate {rates[i][0]}, offset {k[j] / FS:+.2f} s | no drift: {Z[e][n].max():.1f} at {k[Z[e][n].argmax()] / FS:+.2f} s")

print("== offsets that change during the episode: best z in 6 blocks of 180 s, offset within -2..+8 s")
near = (k >= -100) & (k <= 400)
for name, group in (("season 9", S9), ("season 7", S7)):
    for e in group:
        row = []
        for b in range(6):
            y = np.zeros(T)
            y[b * 9000:(b + 1) * 9000] = z(Y[e][b * 9000:(b + 1) * 9000])
            c = np.fft.irfft(np.fft.rfft(D[e]) * np.conj(np.fft.rfft(y)), n=T)
            c = c[k % T] / c.std()
            row.append(f"{c[near].max():.1f}@{k[near][c[near].argmax()] / FS:+.1f}")
        print(f"  {EPISODES[e]}: " + "  ".join(row))
