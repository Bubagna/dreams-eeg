"""Plan of the shot-cut analysis, written before any average around the cuts of the newly cleaned EEG was computed."""
import json
import sys
from datetime import datetime
from pathlib import Path

PLAN = {
    "question": "is there an EEG response locked to shot cuts over the visual cortex",
    "data": "subjects 1 and 2, S09E01-08, raw EEG cleaned by raw_clean200.py (variant obs), 1-20 Hz, average reference",
    "occipital": [33, 35, 36, 37, 38, 39],
    "occipital_rule": "the six most posterior electrodes of the 64-channel net (y < -70 mm); 35, 37, 39 are O1, Oz, O2",
    "frontal": [5, 8, 10, 62, 63],
    "frontocentral_rule": "x within 45 mm of the midline, y 0 to 60 mm, z above 100 mm (sound control only)",
    "events": "cuts from find_cuts.py, 2618 per subject, time = middle of the 125 ms between the two frames",
    "start": "videoStartTime of the stimulus log; 1.80 s for subject 2 S09E02, whose log value (4.49 s) contradicts the audio",
    "model": "one regression per episode: response to cuts (-0.2 to 0.8 s), to the audio envelope and to its rises (-0.2 to 0.6 s)",
    "window_s": [0.05, 0.35], "baseline_s": [-0.2, 0.0],
    "statistic": "response power that repeats across episodes: mean inner product between the responses of different episodes "
                 "(electrode x time), precision weighted, each subject divided by its null sd, summed over the two subjects",
    "null": "circular shifts of at least 10 s of the EEG within each episode, after removing the audio part; one-sided",
    "primary": "one test, alpha 0.05. Everything else is exploratory",
    "visual_if": "primary p < 0.05 and the response is not just frontal: survives removal of the four face electrodes",
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "plan.json").exists()
    json.dump({"written": datetime.now().isoformat(timespec="seconds"), **PLAN}, open(out / "plan.json", "w"), indent=1)
