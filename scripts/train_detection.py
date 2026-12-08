"""Module 1 - Detection: train the CNN detector and compare it with CA/OS-CFAR.

Usage:  python scripts/train_detection.py [--quick]
Outputs: models/detector.npz, models/detector.pt, results/detection.json,
         results/figures/det_*.png
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

from common import COL, MODELS, Timer, plt, save_json, savefig  # noqa: F401  (sets sys.path)

import numpy as np
import torch
import torch.nn.functional as F

from radar_ai import detection as D
from radar_ai import dsp
from radar_ai.models_torch import DetNet
from radar_ai.nn_numpy import DetectorNP
from radar_ai.sim import FMCWSimulator

PFA = 1e-4
SNRS = np.arange(-14, 21, 2)


# ------------------------------------------------------------------ data gen
def _train_sample(seed):
    rng = np.random.default_rng(seed)
    sim = FMCWSimulator()
    cl = D.random_clutter(rng, heavy=rng.random() < 0.4)
    tg = D.random_targets(rng, int(rng.integers(1, 9)), (-16.0, 22.0), cl, hard_frac=0.5)
    P, _ = D.make_map(sim, tg, cl, rng)
    return DetectorNP.preprocess(P).astype(np.float16), D.label_mask(P.shape, D.target_cells(sim, tg))


def _eval_sample(args):
    seed, env, snr = args
    rng = np.random.default_rng(seed)
    sim = FMCWSimulator()
    heavy = env == "clutter"
    cl = D.random_clutter(rng, heavy=True) if heavy else None
    snr_arg = (-14.0, 20.0) if snr is None else float(snr)
    tg = D.random_targets(rng, 4, snr_arg, cl, hard_frac=0.6 if heavy else 0.0)
    P, _ = D.make_map(sim, tg, cl, rng)
    S_ca = dsp.ca_cfar_score(P)
    S_os = dsp.os_cfar_score(P)
    return P.astype(np.float32), S_ca, S_os, D.target_cells(sim, tg), [t.label for t in tg]


def gen(fn, args, workers):
    with Pool(workers) as pool:
        return pool.map(fn, args, chunksize=4)


# ------------------------------------------------------------------- training
def train(maps, masks, iters, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DetNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    n_val = max(8, len(maps) // 15)
    Xtr, Ytr = maps[n_val:], masks[n_val:]
    Xva = torch.tensor(maps[:n_val].astype(np.float32))[:, None]
    Yva = torch.tensor(masks[:n_val].astype(np.int64))
    B, W = 16, 128
    hist = []
    for it in range(iters):
        idx = rng.integers(0, len(Xtr), B)
        r0 = rng.integers(0, Xtr.shape[2] - W, B)
        roll = rng.integers(0, Xtr.shape[1], B)
        xb = np.stack([np.roll(Xtr[i, :, r:r + W], s, axis=0) for i, r, s in zip(idx, r0, roll)])
        yb = np.stack([np.roll(Ytr[i, :, r:r + W], s, axis=0) for i, r, s in zip(idx, r0, roll)])
        x = torch.tensor(xb.astype(np.float32))[:, None]
        y = torch.tensor(yb.astype(np.int64))
        loss = _loss(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 250 == 0 or it == iters - 1:
            with torch.no_grad():
                vl = float(_loss(net(Xva), Yva))
            hist.append((it + 1, float(loss.detach()), vl))
            log(f"  iter {it + 1:5d}  train {hist[-1][1]:.4f}  val {vl:.4f}", flush=True)
    return net, hist


def _loss(logit, y):
    """Class-balanced BCE: mean over positive cells + mean over negative cells
    (cells next to a target are ignored, they are neither clean hits nor FAs)."""
    pos, neg = (y == D.POS), (y == D.NEG)
    l = F.binary_cross_entropy_with_logits(logit, pos.float(), reduction="none")
    lp = l[pos].mean() if pos.any() else logit.sum() * 0
    return lp + l[neg].mean()


# ----------------------------------------------------------------- evaluation
def cnn_scores(net, Ps):
    out = []
    with torch.no_grad():
        for P in Ps:
            x = torch.tensor(DetectorNP.preprocess(P))[None, None]
            out.append(torch.sigmoid(net(x))[0].numpy())
    return out


def run_eval(net, workers, n_per_snr, n_cal, seed0):
    res = {}
    for env in ("noise", "clutter"):
        with Timer(f"eval-gen {env}"):
            cal = gen(_eval_sample, [(seed0 + i, env, None) for i in range(n_cal)], workers)
            ev = gen(_eval_sample, [(seed0 + 10_000 + 100 * j + i, env, s)
                                    for j, s in enumerate(SNRS) for i in range(n_per_snr)], workers)
        S_cnn_cal = cnn_scores(net, [c[0] for c in cal])
        S_cnn_ev = cnn_scores(net, [e[0] for e in ev])
        dets = {"CA-CFAR": ([c[1] for c in cal], [e[1] for e in ev]),
                "OS-CFAR": ([c[2] for c in cal], [e[2] for e in ev]),
                "CNN": (S_cnn_cal, S_cnn_ev)}
        thr = {}
        out = {"snr_db": SNRS, "pd": {}, "pd_by_kind": {}}
        for name, (Scal, Sev) in dets.items():
            fa = np.concatenate([D.fa_scores(S, c[3]) for S, c in zip(Scal, cal)])
            thr[name] = D.threshold_for_pfa(fa, PFA)
            pd, kinds = [], {}
            for j, s in enumerate(SNRS):
                block = range(j * n_per_snr, (j + 1) * n_per_snr)
                hits = []
                for i in block:
                    ts = D.target_scores(Sev[i], ev[i][3]) >= thr[name]
                    hits.extend(ts)
                    if 4 <= s <= 10:
                        for h, k in zip(ts, ev[i][4]):
                            kinds.setdefault(k, []).append(h)
                pd.append(np.mean(hits))
            out["pd"][name] = pd
            out["pd_by_kind"][name] = {k: [float(np.mean(v)), len(v)] for k, v in kinds.items()}
            # realised Pfa on the evaluation maps (check of calibration)
            fa_ev = np.concatenate([D.fa_scores(S, e[3]) for S, e in zip(Sev, ev)])
            out.setdefault("pfa_realised", {})[name] = float(np.mean(fa_ev >= thr[name]))
        out["threshold"] = thr
        out["n_targets_per_snr"] = 4 * n_per_snr
        res[env] = out
        res[env]["_scores"] = (dets, cal, ev)
    # Pfa drift: thresholds calibrated in noise-only, applied in clutter
    drift = {}
    dets_c, cal_c, ev_c = res["clutter"]["_scores"]
    for name, (Scal, _) in dets_c.items():
        fa = np.concatenate([D.fa_scores(S, c[3]) for S, c in zip(Scal, cal_c)])
        drift[name] = float(np.mean(fa >= res["noise"]["threshold"][name]))
    res["pfa_drift_noise_to_clutter"] = drift
    return res


def plots(res, hist):
    """Pd curves and training curve (example map: scripts/make_figures.py)."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, env, title in zip(axs, ("noise", "clutter"),
                              ("Noise only (CFAR's home turf)", "Clutter + close/slow/in-clutter targets")):
        r = res[env]
        for k in ("CA-CFAR", "OS-CFAR", "CNN"):
            ax.plot(r["snr_db"], r["pd"][k], "o-", ms=4, color=COL[k], label=k)
        ax.set_title(title)
        ax.set_xlabel("Per-channel RD SNR [dB]")
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel(f"Probability of detection (Pfa = {PFA:g})")
    axs[0].legend(loc="lower right")
    savefig(fig, "det_pd_vs_snr.png")

    it, tr, va = zip(*hist)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(it, tr, label="train (batch)")
    ax.plot(it, va, label="validation")
    ax.set_xlabel("iteration")
    ax.set_ylabel("weighted BCE")
    ax.legend()
    savefig(fig, "det_training.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small run for smoke testing")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(max(1, a.workers))
    n_train, iters, n_per_snr, n_cal = (200, 800, 3, 20) if a.quick else (1500, 3000, 40, 150)

    with Timer("train-gen"):
        data = gen(_train_sample, list(range(1_000_000, 1_000_000 + n_train)), a.workers)
    maps = np.stack([d[0] for d in data])
    masks = np.stack([d[1] for d in data])
    with Timer("train"):
        t0 = time.time()
        net, hist = train(maps, masks, iters)
        train_s = time.time() - t0
    net.eval()
    net.export(MODELS / "detector.npz")
    torch.save(net.state_dict(), MODELS / "detector.pt")

    res = run_eval(net, a.workers, n_per_snr, n_cal, seed0=5_000_000)

    # timing per full 64x512 map
    dets_c, cal_c, ev_c = res["clutter"]["_scores"]
    P = ev_c[len(ev_c) // 2][0]
    tim = {}
    for name, fn in (("CA-CFAR", dsp.ca_cfar_score), ("OS-CFAR", dsp.os_cfar_score),
                     ("CNN (NumPy)", DetectorNP().score)):
        t0 = time.time()
        for _ in range(5):
            fn(P)
        tim[name] = (time.time() - t0) / 5 * 1e3
    with torch.no_grad():
        x = torch.tensor(DetectorNP.preprocess(P))[None, None]
        t0 = time.time()
        for _ in range(5):
            net(x)
        tim["CNN (PyTorch)"] = (time.time() - t0) / 5 * 1e3

    plots(res, hist)

    for env in ("noise", "clutter"):
        res[env].pop("_scores")
    res.update(timing_ms_per_map=tim, train_seconds=train_s, n_train_maps=n_train, iters=iters,
               pfa=PFA, n_params=int(sum(p.numel() for p in net.parameters())), history=hist)
    save_json(res, "detection.json")
    print({k: res[k] for k in ("pfa_drift_noise_to_clutter", "timing_ms_per_map")})
    for env in ("noise", "clutter"):
        print(env, {k: np.round(v, 2).tolist() for k, v in res[env]["pd"].items()})
        print(env, "pd_by_kind", res[env]["pd_by_kind"], "pfa realised", res[env]["pfa_realised"])


if __name__ == "__main__":
    main()
