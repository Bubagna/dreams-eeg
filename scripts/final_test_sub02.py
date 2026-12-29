"""final_test.py, unchanged, on the EEG of another folder. Usage: final_test_sub02.py DATA_DIR RUN_DIR [cpu]"""
import hashlib
import sys
from pathlib import Path

import retrieval_data

data, run = Path(sys.argv[1]), Path(sys.argv[2])
retrieval_data.OUT = data
assert (data / "eeg_s9_200hz_uv.npy").exists()
assert hashlib.sha256((run / "frozen.json").read_bytes()).hexdigest() == "d1fe1fd895d3c7d1bde5f296138406cf1119070263ec776f739562402989f0ec"
src = Path(__file__).with_name("final_test.py").read_text()
if len(sys.argv) > 3 and sys.argv[3] == "cpu":
    import train_encoder

    train_encoder.DEV = "cpu"
print("EEG from", data, "| device", "cpu" if len(sys.argv) > 3 else "cuda", flush=True)
sys.argv = ["final_test.py", str(run)]
exec(compile(src, "final_test.py", "exec"), {"__name__": "__main__"})
