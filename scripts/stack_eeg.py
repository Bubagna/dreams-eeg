"""Stream the EEG tar into one (27000, 64, 800) float32 array in microvolts, at 1000 Hz."""
import io
import tarfile

import numpy as np

from common import N_CLIPS, N_EEG, RAW, SCRATCH, SEG_LEN, SEG_PER_CLIP

n = N_CLIPS * SEG_PER_CLIP
out = np.lib.format.open_memmap(SCRATCH / "eeg_1000hz_uv.npy", mode="w+", dtype=np.float32, shape=(n, N_EEG, SEG_LEN))
rows = np.zeros(n, dtype=int)
with tarfile.open(RAW / "sub-0001/EEG_preprocessed_data.tar", "r|", bufsize=1 << 24) as tar:
    for member in tar:
        if not member.isfile():
            continue
        i = int(member.name.split("/")[-1][:-4])
        x = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
        assert x.shape[1] == SEG_LEN and x.dtype == np.float64 and rows[i] == 0, (member.name, x.shape)
        rows[i] = x.shape[0]
        out[i] = x[:N_EEG] * 1e6
assert (rows > 0).all(), np.flatnonzero(rows == 0)
out.flush()
np.save(SCRATCH / "eeg_rows.npy", rows)
print("segments", n, "rows per episode", [sorted(set(r)) for r in rows.reshape(20, -1).tolist()])
