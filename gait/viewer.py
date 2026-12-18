"""Build a portable browser view of the final test. No raw IMU samples embedded."""
import json
from pathlib import Path

import numpy as np

from .data import HOP, HZ
from .metrics import confirmed_onsets
from .plot import COLORS, NAMES


def export_viewer(frame, out):
    classes = list(NAMES)
    clips = []
    for key, g in frame.groupby("trial"):
        times = g.time_s.to_numpy()
        markers = confirmed_onsets(times, g.state)
        code = {k: str(i) for i, k in enumerate(classes)}
        clips.append(dict(key=key, start=round(times[0], 3),
                          truth="".join(g.truth.map(code)),
                          decision="".join(g.decision.map(code)),
                          confidence=np.rint(g.mode_confidence * 1000).astype(int).tolist(),
                          events=np.searchsorted(times, markers).tolist(),
                          slope=json.loads(g.slope_deg.to_json(orient="values", double_precision=2)),
                          target=json.loads(g.slope_true.to_json(orient="values", double_precision=3))))
    data = dict(names=list(NAMES.values()), colors=[COLORS[k] for k in classes],
                clips=clips, step=HOP/HZ)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.html").read_text()
    (out / "pregled.html").write_text(template.replace("/*INSERT_DATA*/", payload))
