"""Read-only access to the result files. Main runs: results/. Follow-up runs: results_followup/."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN, FOLLOW = ROOT / "results", ROOT / "results_followup"
BUILD = ROOT / "build"


def load(name, root=MAIN):
    p = root / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def crossing(runs, ref):
    """Time at which the mean validation-loss curve first reaches ref (the paper's T definition), or None."""
    val, time = np.mean([r["val"] for r in runs], 0), np.mean([r["time"] for r in runs], 0)
    hit = np.nonzero(val <= ref)[0]
    return float(time[hit[0]]) if len(hit) else None


def ratio_medians(block, engine):
    """Median over repeats of time(engine)/time(backprop), each normalised by the plain forward pass."""
    t = block["times"]
    base = np.array(t["base"])
    return float(np.median(np.array(t[engine]) / base) / np.median(np.array(t["bp"]) / base))
