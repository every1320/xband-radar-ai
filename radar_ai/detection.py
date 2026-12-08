"""Detection module: scene generation, dataset building and fair Pd/Pfa evaluation.

Fairness rules used for every detector (CA-CFAR, OS-CFAR, CNN):
  * the same maps, the same target-neighbourhood definitions;
  * the threshold of each detector is calibrated empirically to the same
    cell-level false-alarm probability on a separate calibration set from the
    same environment;
  * a target counts as detected if the score in its 3x3 neighbourhood exceeds
    the threshold; false alarms are counted on cells outside +/-2 cells of any
    target.
"""
from __future__ import annotations

import numpy as np

from . import dsp
from .config import DEFAULT, RadarConfig
from .sim import ClutterSpec, FMCWSimulator, PointTarget

NEG, POS, IGN = 0, 1, 2


def random_clutter(rng, heavy: bool) -> ClutterSpec | None:
    if not heavy and rng.random() < 0.35:
        return None
    patch = None
    if heavy or rng.random() < 0.45:
        r1 = rng.uniform(60, 380)
        patch = dict(r1=r1, r2=r1 + rng.uniform(30, 140), v=rng.uniform(-10, 10),
                     sigma_v=rng.uniform(0.8, 2.0), cnr_db=rng.uniform(8, 22))
    return ClutterSpec(cnr0_db=rng.uniform(30, 48) if heavy else rng.uniform(20, 48),
                       r_cut=rng.uniform(150, 400), sigma_v=rng.uniform(0.05, 0.5),
                       shape=rng.uniform(0.6, 4.0), n_discretes=int(rng.integers(1, 6)),
                       patch=patch)


def random_targets(rng, n: int, snr_db, clutter: ClutterSpec | None, hard_frac: float,
                   cfg: RadarConfig = DEFAULT) -> list[PointTarget]:
    """snr_db: scalar (fixed) or (lo, hi) tuple."""
    def snr():
        return float(snr_db) if np.isscalar(snr_db) else float(rng.uniform(*snr_db))

    vmax = cfg.v_max * 0.97
    out: list[PointTarget] = []
    while len(out) < n:
        kind = "free"
        if rng.random() < hard_frac:
            kind = rng.choice(["slow", "pair", "patch"] if (clutter and clutter.patch) else ["slow", "pair"])
        if kind == "free" or not out and kind == "pair":
            out.append(PointTarget(rng.uniform(8, 500), rng.uniform(-vmax, vmax), rng.uniform(-50, 50), snr()))
        elif kind == "slow":
            out.append(PointTarget(rng.uniform(15, 300), rng.uniform(-3.0, 3.0), rng.uniform(-50, 50), snr(), "slow"))
        elif kind == "patch":
            p = clutter.patch
            out.append(PointTarget(rng.uniform(p["r1"], p["r2"]), p["v"] + rng.normal(0, 2.0),
                                   rng.uniform(-50, 50), snr(), "patch"))
        else:  # close pair: interfering target 2-5 range cells and/or 0-3 Doppler bins away
            ref = out[-1]
            dr = rng.uniform(2.0, 5.0) * cfg.range_res * rng.choice([-1, 1])
            dv = rng.uniform(0, 3.0) * cfg.v_res * rng.choice([-1, 1])
            s = float(snr_db) if np.isscalar(snr_db) else ref.snr_db + rng.uniform(-10, 3)
            out.append(PointTarget(float(np.clip(ref.r + dr, 8, 505)), float(np.clip(ref.v + dv, -vmax, vmax)),
                                   rng.uniform(-50, 50), s, "pair"))
    return out


def make_map(sim: FMCWSimulator, targets, clutter, rng):
    cube = dsp.static_clutter_removal(sim.frame(targets, clutter, rng))
    rd = dsp.range_doppler(cube, sim.cfg)
    return dsp.nci(rd), rd


def target_cells(sim: FMCWSimulator, targets) -> np.ndarray:
    c = sim.cfg
    cells = []
    for t in targets:
        d, r = sim.target_cell(t)
        cells.append((int(np.round(d)) % c.n_loops, int(np.clip(np.round(r), 0, c.n_samples - 1))))
    return np.array(cells, int).reshape(-1, 2)


def label_mask(shape, cells) -> np.ndarray:
    nd, nr = shape
    m = np.zeros(shape, np.uint8)
    for d, r in cells:
        dd = (np.arange(d - 1, d + 2)) % nd
        rr = np.clip(np.arange(r - 1, r + 2), 0, nr - 1)
        m[np.ix_(dd, rr)] = np.maximum(m[np.ix_(dd, rr)], IGN)
    for d, r in cells:
        m[d, r] = POS
    return m


def neighbourhood_mask(shape, cells, half=(2, 2)) -> np.ndarray:
    nd, nr = shape
    m = np.zeros(shape, bool)
    for d, r in cells:
        dd = np.arange(d - half[0], d + half[0] + 1) % nd
        rr = np.clip(np.arange(r - half[1], r + half[1] + 1), 0, nr - 1)
        m[np.ix_(dd, rr)] = True
    return m


def target_scores(S, cells) -> np.ndarray:
    nd, nr = S.shape
    out = []
    for d, r in cells:
        dd = np.arange(d - 1, d + 2) % nd
        rr = np.clip(np.arange(r - 1, r + 2), 0, nr - 1)
        out.append(S[np.ix_(dd, rr)].max())
    return np.array(out)


def fa_scores(S, cells) -> np.ndarray:
    return S[~neighbourhood_mask(S.shape, cells)]


def threshold_for_pfa(fa_cells: np.ndarray, pfa: float) -> float:
    return float(np.quantile(fa_cells, 1.0 - pfa))
