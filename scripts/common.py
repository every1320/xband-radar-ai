"""Shared helpers for training/evaluation scripts (paths, plotting style, IO)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
for p in (MODELS, RESULTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

# consistent colours: classical = cool/grey, AI = warm
COL = {
    "CA-CFAR": "#7F8C8D", "OS-CFAR": "#2E86C1", "CNN": "#E67E22",
    "FFT": "#7F8C8D", "MUSIC": "#2E86C1", "MUSIC (cal.)": "#1B4F72",
    "DL": "#E67E22", "DL (unit)": "#E67E22", "DL (ideal-trained)": "#F5B041",
    "DL (fine-tuned)": "#C0392B", "DML": "#5B2C6F", "DML (cal. table)": "#5B2C6F",
    "RF (features)": "#2E86C1", "CNN (images)": "#E67E22", "CRB": "#000000",
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.autolayout": True,
})


def save_json(obj, name):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=conv))


def savefig(fig, name):
    fig.savefig(FIGS / name, bbox_inches="tight")
    plt.close(fig)


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"[{self.label}] {time.time() - self.t:.1f} s", flush=True)
