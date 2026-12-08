"""Module 2 - DOA: train single-snapshot DL estimators and compare with FFT/MUSIC.

Scenarios
  S1 ideal array                         FFT | MUSIC (FBSS) | DL (ideal)       + CRB
  S2 this hardware unit (gain/phase/coupling errors)
                                         FFT | MUSIC | MUSIC (cal.) | DL (ideal-trained) | DL (unit)
  S3 field failure of one Rx (4 virtual channels dead), not seen in training
                                         FFT (cal., masked) | DL (unit) | DL (fine-tuned)
  S4 three sources (network trained on <= 2)  MUSIC | DL (ideal)

Usage:  python scripts/train_doa.py [--quick]
"""
from __future__ import annotations

import argparse
import time

from common import COL, MODELS, Timer, plt, save_json, savefig

import numpy as np
import torch
import torch.nn.functional as F

from radar_ai import doa as A
from radar_ai import dsp
from radar_ai.array import ArrayModel, random_unit
from radar_ai.config import DEFAULT as CFG
from radar_ai.models_torch import DoaNet
from radar_ai.nn_numpy import DoaNP

SNR_LIST = np.arange(-10, 31, 5)
SEP_LIST = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0])
FAILED_RX = (5,)


def train(array, iters, seed, init=None, perturb=0.0, lr=1e-3, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DoaNet(n_out=len(A.GRID))
    if init is not None:
        net.load_state_dict(init.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.1)
    hist = []
    vY, vL = A.training_batch(np.random.default_rng(seed + 99), array, 2048, perturb=perturb)
    vx, vl = torch.tensor(A.features(vY)), torch.tensor(vL)
    for it in range(iters):
        Y, L = A.training_batch(rng, array, 256, perturb=perturb)
        loss = F.binary_cross_entropy_with_logits(net(torch.tensor(A.features(Y))), torch.tensor(L))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 1000 == 0 or it == iters - 1:
            with torch.no_grad():
                v = float(F.binary_cross_entropy_with_logits(net(vx), vl))
            hist.append((it + 1, float(loss.detach()), v))
            log(f"  iter {it + 1:6d} train {hist[-1][1]:.4f} val {v:.4f}", flush=True)
    net.eval()
    return net, hist


def export(net, name):
    net.export(MODELS / f"{name}.npz", A.GRID)
    torch.save(net.state_dict(), MODELS / f"{name}.pt")
    return DoaNP(MODELS / f"{name}.npz")


# ------------------------------------------------------------------ metrics
def rmse_vs_snr(rng, array, methods, n_trials):
    out = {m: [] for m in methods}
    out["outlier_rate"] = {m: [] for m in methods}
    crb = []
    for snr in SNR_LIST:
        ang = A.draw_angles(rng, n_trials, 1, ang_lim=50)
        Y = A.make_snapshots(rng, array, ang, snr)
        crb.append(np.sqrt(np.mean(dsp.crb_single_deg(snr, CFG.n_virt, ang[:, 0]) ** 2)))
        for m, fn in methods.items():
            est = fn(Y, 1)
            err = est[:, 0] - ang[:, 0]
            out[m].append(float(np.sqrt(np.mean(err ** 2))))
            out["outlier_rate"][m].append(float(np.mean(np.abs(err) > 5.0)))
    out["CRB"] = [float(c) for c in crb]
    return out


def resolution(rng, array, methods, n_trials, k=2, seps=SEP_LIST, snr=20.0):
    out = {m: [] for m in methods}
    for s in seps:
        ang = A.draw_angles(rng, n_trials, k, sep=s, ang_lim=45)
        Y = A.make_snapshots(rng, array, ang, snr)
        for m, fn in methods.items():
            est = fn(Y, k)
            err = np.abs(np.sort(est, 1) - ang)
            out[m].append(float(np.mean(np.all(err < s / 2, axis=1))))
    return out


def loop(fn):
    return lambda Y, k: np.stack([fn(y, k) for y in Y])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    iters, ft_iters, n_tr = (600, 200, 60) if a.quick else (20000, 4000, 400)
    pos = CFG.virt_pos
    ideal = ArrayModel(CFG)
    unit = random_unit(CFG, seed=7)
    unit_failed = unit.with_failed_rx(FAILED_RX)
    res = {"unit": unit.describe(), "grid_step_deg": 0.5, "n_trials": n_tr,
           "rayleigh_deg": CFG.angle_res_deg}

    t0 = time.time()
    with Timer("train DL ideal"):
        net_i, h_i = train(ideal, iters, seed=1)
    with Timer("train DL unit"):
        net_u, h_u = train(unit, iters, seed=2, perturb=0.03)
    with Timer("fine-tune DL unit -> failed Rx"):
        net_f, h_f = train(unit_failed, ft_iters, seed=3, init=net_u, perturb=0.03, lr=3e-4)
    res["train_seconds"] = time.time() - t0
    res["history"] = {"ideal": h_i, "unit": h_u, "finetune": h_f}
    res["iters"] = {"main": iters, "finetune": ft_iters}
    dl_i, dl_u, dl_f = export(net_i, "doa_ideal"), export(net_u, "doa_unit"), export(net_f, "doa_unit_failed")

    rng = np.random.default_rng(2024)
    corr_u, _ = A.boresight_calibration(rng, unit)
    corr_f, mask_f = A.boresight_calibration(rng, unit_failed)
    g_i, D_i = dsp.ANG_GRID_FINE[::2], ideal.ideal_steering(dsp.ANG_GRID_FINE[::2])   # exact model
    g_u, D_u = A.calibration_table(rng, unit)          # chamber-measured table of the healthy unit
    D_um = D_u * mask_f[:, None]                       # field: dead channels detected and masked

    m1 = {"FFT": loop(lambda y, k: A.est_fft(y, k, pos)),
          "MUSIC": loop(lambda y, k: A.est_music(y, k)),
          "DML": loop(lambda y, k: A.est_dml_ap(y, k, D_i, g_i)),
          "DL": lambda Y, k: A.est_dl_batch(dl_i, Y, k)}
    m2 = {"FFT": m1["FFT"], "MUSIC": m1["MUSIC"],
          "MUSIC (cal.)": loop(lambda y, k: A.est_music(y, k, corr=corr_u)),
          "DML (cal. table)": loop(lambda y, k: A.est_dml_ap(y, k, D_u, g_u)),
          "DL (ideal-trained)": m1["DL"],
          "DL (unit)": lambda Y, k: A.est_dl_batch(dl_u, Y, k)}
    m3 = {"FFT (cal., masked)": loop(lambda y, k: A.est_fft(y, k, pos, corr=corr_f, mask=mask_f)),
          "DML (cal. table)": loop(lambda y, k: A.est_dml_ap(y * mask_f, k, D_um, g_u)),
          "DL (unit)": m2["DL (unit)"],
          "DL (fine-tuned)": lambda Y, k: A.est_dl_batch(dl_f, Y, k)}

    for name, arr, meth in (("S1", ideal, m1), ("S2", unit, m2), ("S3", unit_failed, m3)):
        with Timer(f"eval {name}"):
            res[name] = {"rmse": rmse_vs_snr(rng, arr, meth, n_tr),
                         "res10": resolution(rng, arr, meth, n_tr, snr=10.0),
                         "res20": resolution(rng, arr, meth, n_tr, snr=20.0)}
    with Timer("eval S4"):
        seps3 = np.array([4.0, 6.0, 8.0, 12.0])
        m4 = {"MUSIC": m1["MUSIC"], "DML": m1["DML"], "DL": m1["DL"]}
        res["S4"] = {"seps": seps3, "res": resolution(rng, ideal, m4, n_tr, k=3, seps=seps3)}
    res["snr_db"], res["seps"] = SNR_LIST, SEP_LIST

    # timing per snapshot (two sources)
    Y = A.make_snapshots(rng, unit, A.draw_angles(rng, 200, 2), 20.0)
    tim = {}
    for m, fn in (("FFT", m1["FFT"]), ("MUSIC", m1["MUSIC"]), ("DML (cal. table)", m2["DML (cal. table)"]),
                  ("DL (NumPy, batch)", m2["DL (unit)"])):
        t1 = time.time()
        fn(Y, 2)
        tim[m] = (time.time() - t1) / len(Y) * 1e3
    t1 = time.time()
    for y in Y[:100]:
        A.est_dl_batch(dl_u, y[None], 2)
    tim["DL (NumPy, one by one)"] = (time.time() - t1) / 100 * 1e3
    res["timing_ms_per_snapshot"] = tim
    save_json(res, "doa.json")
    plots(res)
    for s in ("S1", "S2", "S3"):
        print(s, "res10", {k: np.round(v, 2).tolist() for k, v in res[s]["res10"].items()})
        print(s, "res20", {k: np.round(v, 2).tolist() for k, v in res[s]["res20"].items()})
        print(s, "rmse", {k: np.round(v, 2).tolist() for k, v in res[s]["rmse"].items() if k != "outlier_rate"})
    print("S4", res["S4"]["res"], tim)


def plots(res):
    snr, seps = res["snr_db"], res["seps"]
    titles = {"S1": "S1 - ideal array", "S2": "S2 - real unit (errors + radome)",
              "S3": "S3 - one Rx failed in the field"}

    def col(m):
        return COL.get(m, COL.get(m.split(" (")[0], "#555"))

    fig, axs = plt.subplots(3, 3, figsize=(14, 10.5))
    for j, s in enumerate(("S1", "S2", "S3")):
        ax = axs[0, j]
        r = res[s]["rmse"]
        for m, v in r.items():
            if m in ("outlier_rate", "CRB"):
                continue
            ax.semilogy(snr, v, "o-", ms=4, color=col(m), label=m)
        ax.semilogy(snr, r["CRB"], "k--", lw=1, label="CRB")
        ax.set_title(titles[s] + "\none source, one snapshot")
        ax.set_xlabel("Per-element SNR [dB]")
        ax.set_ylabel("RMSE [deg]")
        ax.legend(fontsize=7)
        for i, key, sn in ((1, "res10", 10), (2, "res20", 20)):
            ax = axs[i, j]
            for m, v in res[s][key].items():
                ax.plot(seps, v, "o-", ms=4, color=col(m), label=m)
            ax.axvline(res["rayleigh_deg"], color="k", ls=":", lw=1)
            ax.text(res["rayleigh_deg"] + 0.1, 0.03, "Rayleigh", fontsize=8)
            ax.set_title(f"two equal sources, {sn} dB, one snapshot")
            ax.set_xlabel("Separation [deg]")
            ax.set_ylabel("P(resolved)")
            ax.set_ylim(-0.02, 1.02)
            ax.legend(fontsize=7)
    savefig(fig, "doa_overview.png")

    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m, v in res["S4"]["res"].items():
        ax.plot(res["S4"]["seps"], v, "o-", color=col(m), label=m)
    ax.set_title("S4 - three sources (DL trained on <= 2)")
    ax.set_xlabel("Spacing between neighbours [deg]")
    ax.set_ylabel("P(all resolved)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    savefig(fig, "doa_three_sources.png")


if __name__ == "__main__":
    main()
