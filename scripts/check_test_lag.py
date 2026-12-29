"""One fixed check on episodes 19-20: season 9 decoder, band 0.3-8 Hz, alpha 0.1, same lags. Nothing is tuned here."""
import sys

sys.argv = ["", "0.3", "8", "0.1", "scratch/sub01_beh"]
exec(open("scripts/check_offsets.py").read().split("beh = {}")[0])

w = decoder(None)
allv = list(range(30))
fall = np.conj(np.fft.rfft(Y))
k = np.arange(-15 * FS, 15 * FS + 1)
pooled = 0
for e in (18, 19):
    p = z(w @ lagged(load_eeg(e), 0))
    c = np.fft.irfft(np.fft.rfft(p) * fall, n=T, axis=-1) / T
    c /= c.std()
    own, m = c[e][k % T], c[:, 60:101].max(1)
    pooled = pooled + own / np.sqrt(2)
    print(f"episode {e + 1}: own video max z {own.max():.1f} at {k[own.argmax()] / FS:+.2f} s; z at the fixed +1.6 s: {c[e, 80]:.1f}; "
          f"max z in +1.2..+2.0 s: {m[e]:.1f}, rank of own video {int((m > m[e]).sum()) + 1} of 30, best video {m.argmax()}")
print(f"both: max z {pooled.max():.1f} at {k[pooled.argmax()] / FS:+.2f} s; z at the fixed +1.6 s: {pooled[k == 80][0]:.1f}; at 0 s: {pooled[k == 0][0]:.1f}")
