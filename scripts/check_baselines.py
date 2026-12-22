"""Second look at the classical side of the comparison, without retraining anything.

1. Detection in clutter. In train_detection.py every detector gets ONE threshold per environment. The few Doppler bins with
   residual clutter then set the CFAR threshold for the whole map. A fielded radar would not do that, so here each detector
   also gets one threshold per Doppler bin (same calibration maps, same Pfa).
2. DOA speed. The network is timed on a batch, the ML estimator was timed in a Python loop. Here both are vectorised.

Usage:  python scripts/check_baselines.py        (about 5 min; needs the trained models)
Output: results/baseline_checks.json, results/figures/det_pd_doppler_threshold.png
"""
from __future__ import annotations

import time

from common import COL, plt, save_json, savefig  # sets sys.path

import numpy as np
from threadpoolctl import threadpool_limits

import train_detection as TD
from radar_ai import detection as D
from radar_ai import doa as A
from radar_ai.array import random_unit
from radar_ai.config import DEFAULT as CFG
from radar_ai.nn_numpy import DetectorNP, DoaNP

N_PER_SNR, N_CAL, SEED0 = 40, 150, 5_000_000          # as in train_detection.py


def logit(S):
    return np.log(np.clip(S, 1e-12, None)) - np.log(np.clip(1 - S, 1e-12, None))


def detection(workers=2):
    cal = TD.gen(TD._eval_sample, [(SEED0 + i, "clutter", None) for i in range(N_CAL)], workers)
    ev = TD.gen(TD._eval_sample, [(SEED0 + 10_000 + 100 * j + i, "clutter", s)
                                  for j, s in enumerate(TD.SNRS) for i in range(N_PER_SNR)], workers)
    net = DetectorNP()
    S = {"CA-CFAR": ([c[1] for c in cal], [e[1] for e in ev]), "OS-CFAR": ([c[2] for c in cal], [e[2] for e in ev]),
         "CNN": ([logit(net.score(c[0])) for c in cal], [logit(net.score(e[0])) for e in ev])}
    out = {"snr_db": TD.SNRS, "pd": {}, "pfa_realised": {}}
    for name, (Sc, Se) in S.items():
        masks = [~D.neighbourhood_mask(s.shape, c[3]) for s, c in zip(Sc, cal)]
        thr = {"one": np.quantile(np.concatenate([s[m] for s, m in zip(Sc, masks)]), 1 - TD.PFA),
               "per_doppler": np.array([np.quantile(np.concatenate([s[d][m[d]] for s, m in zip(Sc, masks)]), 1 - TD.PFA)
                                        for d in range(CFG.n_loops)])[:, None]}
        for kind, T in thr.items():
            Z = [s - T for s in Se]
            hit = np.concatenate([D.target_scores(z, e[3]) >= 0 for z, e in zip(Z, ev)]).reshape(len(TD.SNRS), -1)
            out["pd"].setdefault(kind, {})[name] = hit.mean(1)
            out["pfa_realised"].setdefault(kind, {})[name] = float(np.mean([np.mean(D.fa_scores(z, e[3]) >= 0) for z, e in zip(Z, ev)]))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name in S:
        ax.plot(TD.SNRS, out["pd"]["per_doppler"][name], "o-", ms=4, color=COL[name], label=f"{name}, threshold per Doppler bin")
        ax.plot(TD.SNRS, out["pd"]["one"][name], ":", lw=1.4, color=COL[name], label=f"{name}, one threshold")
    ax.set_xlabel("Per-channel RD SNR [dB]")
    ax.set_ylabel(f"Pd in clutter (Pfa = {TD.PFA:g})")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    savefig(fig, "det_pd_doppler_threshold.png")
    return out


def doa():
    unit, rng = random_unit(CFG, seed=7), np.random.default_rng(5)
    g, Dt = A.calibration_table(rng, unit)
    net = DoaNP(TD.MODELS / "doa_unit.npz")
    Y = A.make_snapshots(rng, unit, A.draw_angles(rng, 200, 2), 20.0)
    fns = {"ML, loop": lambda: np.stack([A.est_dml_ap(y, 2, Dt, g) for y in Y]), "ML, batch": lambda: A.est_dml_batch(Y, 2, Dt, g),
           "DL, batch": lambda: A.est_dl_batch(net, Y, 2), "DL, one by one": lambda: [A.est_dl_batch(net, y[None], 2) for y in Y]}
    tim = {}
    with threadpool_limits(1):
        for k, fn in fns.items():
            reps = []
            for _ in range(2 if "loop" in k or "one" in k else 15):
                t0 = time.perf_counter()
                fn()
                reps.append((time.perf_counter() - t0) / len(Y) * 1e3)
            tim[k] = float(np.median(reps))
    agree = float(np.mean(np.abs(fns["ML, loop"]() - fns["ML, batch"]()).max(1) < 0.05))
    res = {}
    for sep in (1.0, 1.5, 2.0, 2.5, 3.0):
        ang = A.draw_angles(rng, 4000, 2, sep=sep, ang_lim=45)
        Y2 = A.make_snapshots(rng, unit, ang, 10.0)
        ok = lambda e: float(np.mean(np.all(np.abs(np.sort(e, 1) - ang) < sep / 2, 1)))  # noqa: E731
        res[sep] = {"DL (unit)": ok(A.est_dl_batch(net, Y2, 2)), "ML (cal. table)": ok(A.est_dml_batch(Y2, 2, Dt, g))}
    return {"timing_ms_per_snapshot_1_thread": tim, "ml_loop_vs_batch_agreement": agree,
            "resolution_10dB_4000_trials": {str(k): v for k, v in res.items()}}


if __name__ == "__main__":
    out = {"detection_clutter": detection(), "doa": doa()}
    save_json(out, "baseline_checks.json")
    for kind, v in out["detection_clutter"]["pd"].items():
        print(kind, {k: np.round(p, 2).tolist() for k, p in v.items()}, out["detection_clutter"]["pfa_realised"][kind])
    print(out["doa"])
