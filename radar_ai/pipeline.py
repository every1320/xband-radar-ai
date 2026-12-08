"""End-to-end processing chain used by the dashboard (NumPy only).

raw ADC cube -> static clutter removal -> Range-Doppler -> NCI
  -> detection (CA-CFAR | CNN) -> TDM phase compensation -> DOA (FFT | MUSIC | DL)
  -> track-dwell micro-Doppler -> classification (RF features | CNN)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import doa as A
from . import dsp
from . import microdoppler as M
from .array import ArrayModel, random_unit
from .config import DEFAULT, RadarConfig
from .nn_numpy import MODEL_DIR, ClassifierNP, DetectorNP, DoaNP
from .sim import ClutterSpec, FMCWSimulator, PointTarget

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class SceneTarget:
    cls: str
    r: float
    v: float
    az: float
    snr_db: float           # per-channel RD SNR (surveillance mode)
    md_snr_db: float = 10.0  # per-pulse SNR in track-dwell mode


PRESETS = {
    "Mixed airspace (default)": [
        SceneTarget("drone", 120, 6.0, -20.0, 4.0),
        SceneTarget("drone", 120, 6.0, -17.5, 4.0),     # formation partner, 2.5 deg apart
        SceneTarget("bird", 185, -9.0, 15.0, 2.0),
        SceneTarget("human", 60, 1.4, 30.0, 9.0),
        SceneTarget("vehicle", 310, -18.0, -5.0, 12.0),
    ],
    "Drone swarm (close in angle)": [
        SceneTarget("drone", 150, 4.0, -3.0, 6.0),
        SceneTarget("drone", 150, 4.0, -1.0, 6.0),
        SceneTarget("drone", 210, -3.0, 22.0, 3.0),
    ],
    "Slow walkers in clutter": [
        SceneTarget("human", 45, 1.0, -10.0, 8.0),
        SceneTarget("human", 80, -1.6, 12.0, 6.0),
        SceneTarget("vehicle", 140, 9.0, 0.0, 10.0),
    ],
}


def default_clutter(rng) -> ClutterSpec:
    return ClutterSpec(cnr0_db=40.0, r_cut=260.0, sigma_v=0.3, shape=1.2, n_discretes=3,
                       patch=dict(r1=230, r2=300, v=-6.0, sigma_v=1.5, cnr_db=15.0))


class Pipeline:
    def __init__(self, cfg: RadarConfig = DEFAULT):
        self.cfg = cfg
        self.det = DetectorNP()
        self.doa = {"ideal": DoaNP(MODEL_DIR / "doa_ideal.npz"), "unit": DoaNP(MODEL_DIR / "doa_unit.npz")}
        self.cls = ClassifierNP()
        det = json.loads((RESULTS_DIR / "detection.json").read_text())
        self.thr = {env: det[env]["threshold"] for env in ("noise", "clutter")}
        self.units = {"ideal": ArrayModel(cfg), "unit": random_unit(cfg, seed=7)}
        self._rf = None

    # Random-Forest baseline is re-fitted from stored features (no pickles -> no
    # scikit-learn version lock-in on the deployment server).
    @property
    def rf(self):
        if self._rf is None:
            from sklearn.ensemble import RandomForestClassifier
            z = np.load(MODEL_DIR / "rf_features.npz")
            self._rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0,
                                              n_jobs=1).fit(z["F"], z["y"])
        return self._rf

    def run(self, targets: list[SceneTarget], clutter: bool, array: str = "ideal", seed: int = 0,
            classify: bool = True):
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        sim = FMCWSimulator(cfg, self.units[array])
        pts = [PointTarget(t.r, t.v, t.az, t.snr_db, t.cls) for t in targets]
        cl = default_clutter(rng) if clutter else None
        cube = sim.frame(pts, cl, rng)
        rd_raw = dsp.range_doppler(cube, cfg)
        rd = dsp.range_doppler(dsp.static_clutter_removal(cube), cfg)
        P_raw, P = dsp.nci(rd_raw), dsp.nci(rd)
        env = "clutter" if clutter else "noise"
        S = {"CA-CFAR": dsp.ca_cfar_score(P), "CNN": self.det.score(P)}
        dets = {k: dsp.detections_from_score(v, self.thr[env][k], max_n=40) for k, v in S.items()}
        cells = [sim.target_cell(p) for p in pts]

        # DOA + classification on CNN detections
        model = self.doa[array]
        rows = []
        for d, r, sc in dets["CNN"]:
            snap = dsp.tdm_compensate(rd[:, d, r], d, cfg)
            spec_dl = model.spectrum(snap)[0]
            k_dl = int(np.clip(_count_peaks(spec_dl, 0.5), 1, 2))
            az_dl = dsp.pick_peaks(spec_dl, A.GRID, k_dl)
            spec_fft = dsp.bartlett_spectrum(snap, cfg.virt_pos)
            az_fft = dsp.pick_peaks(spec_fft, dsp.ANG_GRID_FINE, 1)
            # match to truth (nearest cell)
            dist = [min(abs((d - c[0] + cfg.n_loops / 2) % cfg.n_loops - cfg.n_loops / 2), 99) + abs(r - c[1])
                    for c in cells]
            j = int(np.argmin(dist)) if cells else -1
            truth = [targets[i] for i in range(len(targets)) if dist[i] <= 2.5] if cells else []
            row = dict(dop_bin=d, rng_bin=r, score=sc, range_m=r * cfg.range_res,
                       vel=(d - cfg.n_loops // 2) * cfg.v_res, az_fft=az_fft.tolist(), az_dl=az_dl.tolist(),
                       spec_dl=spec_dl, spec_fft=spec_fft / spec_fft.max(), truth=truth, cls=None)
            if classify and truth:
                t = targets[j]
                x, meta = M.signature(t.cls, rng, t.md_snr_db, v=t.v)
                v_est = row["vel"]
                img = M.images(x, v_est)
                row.update(img=img, p_cnn=self.cls.proba(img, v_est),
                           p_rf=self.rf.predict_proba(M.features(img, v_est)[None])[0], cls=t.cls)
            rows.append(row)
        return dict(P_raw=P_raw, P=P, S=S, dets=dets, cells=cells, rows=rows, thr=self.thr[env],
                    targets=targets)


def _count_peaks(spec, thr):
    s = spec
    lm = (s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]) & (s[1:-1] >= thr)
    return int(lm.sum())
