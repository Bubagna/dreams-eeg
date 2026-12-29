"""Irregular steps between the scanner markers of each raw recording."""
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def trev_times(d):
    t0 = datetime.fromisoformat(re.search(r"<recordTime>([^<]+)", (d / "info.xml").read_text()).group(1))
    return np.sort([(datetime.fromisoformat(m) - t0).total_seconds() for f in d.glob("Events_*.xml")
                 for m in re.findall(r"<event>\s*<beginTime>([^<]+)</beginTime>(?:(?!</event>).)*?<code>TREV", f.read_text(), re.S)])


if __name__ == "__main__":
    for d in sorted(Path(sys.argv[1]).glob("sub0*_*.mff")):
        t = trev_times(d)
        s = np.diff(t)
        bad = np.flatnonzero(np.abs(s - 0.8) > 0.01)
        print(d.name, len(t), "irregular steps:", [(int(i), round(float(t[i]), 2), round(float(s[i]), 3)) for i in bad[:8]], f"({len(bad)})")
