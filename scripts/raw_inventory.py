"""Dates, durations and events of the raw EGI recordings of subject 1. Participant codes are only compared, never printed."""
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

tag = lambda n: n.tag.split("}")[-1]
codes = {}
print("file | recorded | duration s | same participant prefix | ID date and episode code | events: count, first s, median step s, last s")
for d in sorted(Path(sys.argv[1]).glob("sub0*_*.mff")):
    rec = re.search(r"<recordTime>([^<]+)", (d / "info.xml").read_text()).group(1)
    t0 = datetime.fromisoformat(rec)
    dur = sum(int(x) for x in re.findall(r"<endTime>(\d+)", (d / "epochs.xml").read_text())[-1:]) / 1e6
    pid = re.search(r"Patient ID</name>\s*<data[^>]*>([^<]*)", (d / "subject.xml").read_text())
    pid = pid.group(1) if pid else ""
    prefix = re.match(r"\D*", pid).group()
    codes.setdefault(prefix, len(codes) + 1)
    ev = {}
    for f in d.glob("Events_*.xml"):
        for e in ET.parse(f).getroot():
            if tag(e) == "event":
                kv = {tag(c): c.text for c in e}
                ev.setdefault(kv.get("code"), []).append((datetime.fromisoformat(kv["beginTime"]) - t0).total_seconds())
    s = "; ".join(f"{k}: {len(v)}, {min(v):.3f}, {np.median(np.diff(sorted(v))) if len(v) > 1 else 0:.4f}, {max(v):.1f}" for k, v in ev.items())
    print(f"{d.name} | {rec[:19]} | {dur:7.1f} | group {codes[prefix]} | {pid[len(prefix):]} | {s}")
