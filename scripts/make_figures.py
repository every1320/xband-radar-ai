"""Illustrative figures for README / report, built from the trained NumPy models.

Usage:  python scripts/make_figures.py
"""
from __future__ import annotations

import json

from common import COL, RESULTS, plt, savefig

import numpy as np

from radar_ai import detection as D
from radar_ai import doa as A
from radar_ai import dsp
from radar_ai.array import random_unit
from radar_ai.config import DEFAULT as CFG
from radar_ai.nn_numpy import MODEL_DIR, DetectorNP, DoaNP
from radar_ai.pipeline import PRESETS, Pipeline
from radar_ai.sim import FMCWSimulator, PointTarget, ClutterSpec


def _rd_axes(ax, P, title, vmax=40):
    ext = [0, CFG.r_max, -CFG.v_max, CFG.v_max]
    ax.imshow(10 * np.log10(np.maximum(P, 1e-3)), aspect="auto", origin="lower", extent=ext,
              cmap="viridis", vmin=-5, vmax=vmax)
    ax.set_title(title)
    ax.set_ylabel("Velocity [m/s]")
    ax.grid(False)


def _xy(cells):
    return [c[1] * CFG.range_res for c in cells], [(c[0] - CFG.n_loops // 2) * CFG.v_res for c in cells]


def detection_example():
    thr = json.loads((RESULTS / "detection.json").read_text())["clutter"]["threshold"]
    sim = FMCWSimulator()
    rng = np.random.default_rng(21)
    cl = ClutterSpec(cnr0_db=42, r_cut=300, sigma_v=0.35, shape=1.0, n_discretes=4,
                     patch=dict(r1=200, r2=290, v=-5.0, sigma_v=1.5, cnr_db=16))
    tg = [PointTarget(80, 12.0, 10, 6.0), PointTarget(150, 1.6, -20, 8.0),
          PointTarget(153, 2.6, 5, 6.0), PointTarget(240, -4.0, 0, 8.0), PointTarget(400, -15, 30, 6.0)]
    cube = sim.frame(tg, cl, rng)
    P_raw = dsp.nci(dsp.range_doppler(cube))
    P = dsp.nci(dsp.range_doppler(dsp.static_clutter_removal(cube)))
    cells = D.target_cells(sim, tg)
    S = {"CA-CFAR": dsp.ca_cfar_score(P), "OS-CFAR": dsp.os_cfar_score(P), "CNN": DetectorNP().score(P)}
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    _rd_axes(axs[0], P_raw, "Raw NCI Range-Doppler map (ground clutter, discretes, weather patch)", vmax=55)
    _rd_axes(axs[1], P, "After zero-Doppler clutter removal - detections at Pfa = 1e-4")
    for ax in axs:
        x, y = _xy(cells)
        ax.scatter(x, y, s=140, facecolors="none", edgecolors="red", lw=1.6, label="truth")
    marks = {"CA-CFAR": ("s", 70), "OS-CFAR": ("D", 50), "CNN": ("x", 60)}
    summary = []
    for k, Sk in S.items():
        dl = dsp.detections_from_score(Sk, thr[k])
        x, y = _xy([(d, r) for d, r, _ in dl])
        mk, sz = marks[k]
        axs[1].scatter(x, y, marker=mk, s=sz, facecolors="none" if mk != "x" else None,
                       edgecolors=COL[k] if mk != "x" else None, color=COL[k], lw=1.6, label=k)
        hit = int((D.target_scores(Sk, cells) >= thr[k]).sum())
        summary.append(f"{k}: {hit}/{len(cells)}")
    axs[1].legend(loc="upper right", fontsize=8, ncol=4)
    axs[1].set_xlabel("Range [m]   (targets: per-channel SNR 6-8 dB;  hits - " + ", ".join(summary) + ")")
    savefig(fig, "det_example.png")


def doa_example():
    unit = random_unit(CFG, seed=7)
    rng = np.random.default_rng(5)
    ang = np.array([[8.0, 10.0]])
    y = A.make_snapshots(rng, unit, ang, 10.0)[0]
    corr, _ = A.boresight_calibration(rng, unit)
    dl = DoaNP(MODEL_DIR / "doa_unit.npz").spectrum(y)[0]
    sf = dsp.bartlett_spectrum(y * corr, CFG.virt_pos)
    sm = dsp.fbss_music_spectrum(y * corr, 2)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    g = dsp.ANG_GRID_FINE
    ax.plot(g, sf / sf.max(), color=COL["FFT"], label="FFT beam (calibrated)")
    ax.plot(g, sm / sm.max(), color=COL["MUSIC"], label="FBSS-MUSIC (calibrated)")
    ax.plot(A.GRID, dl, color=COL["DL"], lw=2.2, label="DL (unit-trained)")
    for a in ang[0]:
        ax.axvline(a, color="r", ls=":", lw=1.2)
    ax.set_xlim(-5, 23)
    ax.set_xlabel("Azimuth [deg]")
    ax.set_ylabel("normalised spectrum")
    ax.set_title("Two drones 2 deg apart (Rayleigh 3.6 deg), 10 dB, one snapshot, real unit")
    ax.legend(fontsize=8)
    savefig(fig, "doa_example.png")


def e2e_example():
    out = Pipeline().run(PRESETS["Mixed airspace (default)"], clutter=True, array="ideal", seed=3)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    _rd_axes(axs[0], out["P_raw"], "Raw NCI RD map", vmax=55)
    _rd_axes(axs[1], out["P"], "Processed + detections")
    x, y = _xy(out["cells"])
    for ax in axs:
        ax.scatter(x, y, s=140, facecolors="none", edgecolors="red", lw=1.6, label="truth")
        ax.set_xlabel("Range [m]")
    for k, mk in (("CA-CFAR", "s"), ("CNN", "x")):
        dl = out["dets"][k]
        x, y = _xy([(d, r) for d, r, _ in dl])
        axs[1].scatter(x, y, marker=mk, s=60, color=COL[k], facecolors="none" if mk == "s" else None,
                       edgecolors=COL[k] if mk == "s" else None, lw=1.6, label=k)
    axs[1].legend(fontsize=8, loc="upper right")
    savefig(fig, "e2e_example.png")
    return out


def pipeline_diagram():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2.3)
    ax.axis("off")
    boxes = [(0.1, 1.2, "Raw ADC\n32 ch x 64 x 512", False), (1.65, 1.2, "Static clutter\nremoval", False),
             (3.2, 1.2, "Range-Doppler\nFFT + NCI", False), (4.75, 1.2, "Detection\nCFAR | CNN", True),
             (6.3, 1.2, "TDM phase\ncompensation", False), (7.85, 1.2, "DOA\nFFT/MUSIC/DML | DL", True),
             (4.75, 0.1, "Track-dwell\nmicro-Doppler", False), (7.85, 0.1, "Classification\nRF | CNN", True)]
    for x, y, t, ai in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 1.35, 0.85, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#FDEBD0" if ai else "#EBF5FB", ec="#E67E22" if ai else "#2E86C1", lw=1.4))
        ax.text(x + 0.675, y + 0.425, t, ha="center", va="center", fontsize=8.5)
    arr = dict(arrowstyle="->", color="#34495E", lw=1.2)
    for x0, x1 in ((1.45, 1.65), (3.0, 3.2), (4.55, 4.75), (6.1, 6.3), (7.65, 7.85)):
        ax.annotate("", (x1, 1.625), (x0, 1.625), arrowprops=arr)
    ax.annotate("", (5.425, 0.95), (5.425, 1.2), arrowprops=arr)
    ax.annotate("", (7.85, 0.525), (6.1, 0.525), arrowprops=arr)
    ax.text(9.45, 1.62, "orange = AI vs classical\ncompared on identical data", fontsize=8.5, color="#784212", va="center")
    savefig(fig, "pipeline.png")


if __name__ == "__main__":
    pipeline_diagram()
    detection_example()
    doa_example()
    e2e_example()
    print("figures written")
