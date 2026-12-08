"""Module 3 - Classification: micro-Doppler CNN vs hand-crafted features + Random Forest.

Usage:  python scripts/train_classifier.py [--quick]
Outputs: models/classifier.npz/.pt, models/rf_features.npz, results/classification.json,
         results/figures/cls_*.png
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

from common import COL, MODELS, Timer, plt, save_json, savefig

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from radar_ai import microdoppler as M
from radar_ai.models_torch import ClsNet
from radar_ai.nn_numpy import ClassifierNP

SNR_TRAIN = (-10.0, 20.0)
SNR_SWEEP = np.arange(-15, 21, 5)
SPEED_SCALE = 30.0
V_ERR = 0.3   # tracker velocity error used to centre the zoom band [m/s]


def _sample(args):
    seed, cls, snr = args
    rng = np.random.default_rng(seed)
    s = rng.uniform(*SNR_TRAIN) if snr is None else snr
    x, meta = M.signature(cls, rng, s)
    v_est = meta["v"] + rng.normal(0, V_ERR)
    img = M.images(x, v_est)
    return img.astype(np.float16), np.float32(v_est), M.features(img, v_est)


def build(seed0, n_per_class, classes, snr, workers):
    args = [(seed0 + 100_000 * j + i, c, snr) for j, c in enumerate(classes) for i in range(n_per_class)]
    with Pool(workers) as p:
        out = p.map(_sample, args, chunksize=16)
    X = np.stack([o[0] for o in out])
    V = np.array([o[1] for o in out])
    Fe = np.stack([o[2] for o in out])
    y = np.repeat(np.arange(len(classes)), n_per_class)
    return X, V, Fe, y


def train_cnn(X, V, y, Xv, Vv, yv, epochs, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ClsNet(len(M.CLASSES))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(X) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
    xv = torch.tensor(Xv.astype(np.float32))
    sv = torch.tensor(np.abs(Vv) / SPEED_SCALE)
    hist = []
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(X))
        tl = []
        for i in range(0, len(X), 64):
            b = perm[i:i + 64]
            xb = X[b].astype(np.float32)
            xb = np.stack([np.roll(im, rng.integers(0, M.IMG), axis=2) for im in xb])  # time shift
            logits = net(torch.tensor(xb), torch.tensor(np.abs(V[b]) / SPEED_SCALE))
            loss = F.cross_entropy(logits, torch.tensor(y[b]), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            acc = float((net(xv, sv).argmax(1).numpy() == yv).mean())
        hist.append((ep + 1, float(np.mean(tl)), acc))
        log(f"  epoch {ep + 1:3d} loss {np.mean(tl):.3f} val acc {acc:.3f}", flush=True)
    return net, hist


def cnn_proba(net, X, V):
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(X.astype(np.float32)),
                                 torch.tensor(np.abs(V) / SPEED_SCALE)), 1).numpy()


def rf_fit(Fe, y, seed=0):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=seed)
    return rf.fit(Fe, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.workers)
    n_tr, n_va, n_te, n_sw, n_ood, ep = (120, 40, 60, 30, 60, 4) if a.quick else (1200, 200, 400, 150, 400, 30)
    C = M.CLASSES

    with Timer("data"):
        Xtr, Vtr, Ftr, ytr = build(1, n_tr, C, None, a.workers)
        Xva, Vva, Fva, yva = build(2_000_000, n_va, C, None, a.workers)
        Xte, Vte, Fte, yte = build(3_000_000, n_te, C, None, a.workers)
        sweep = {int(s): build(20_000_000 + 1_000_000 * k, n_sw, C, float(s), a.workers)
                 for k, s in enumerate(SNR_SWEEP)}
        Xo, Vo, Fo, _ = build(9_000_000, n_ood, ["fixed_wing"], None, a.workers)

    t0 = time.time()
    with Timer("train CNN"):
        net, hist = train_cnn(Xtr, Vtr, ytr, Xva, Vva, yva, ep)
    train_s = time.time() - t0
    net.export(MODELS / "classifier.npz", C, SPEED_SCALE)
    torch.save(net.state_dict(), MODELS / "classifier.pt")
    rf = rf_fit(Ftr, ytr)
    np.savez_compressed(MODELS / "rf_features.npz", F=Ftr, y=ytr, names=np.array(M.FEATURES))

    P_cnn, P_rf = cnn_proba(net, Xte, Vte), rf.predict_proba(Fte)
    res = {"classes": C, "n_train_per_class": n_tr, "epochs": ep, "train_seconds": train_s,
           "history": hist, "features": M.FEATURES}
    res["acc"] = {"CNN (images)": float((P_cnn.argmax(1) == yte).mean()),
                  "RF (features)": float((P_rf.argmax(1) == yte).mean())}
    res["confusion"] = {"CNN (images)": confusion_matrix(yte, P_cnn.argmax(1)).tolist(),
                        "RF (features)": confusion_matrix(yte, P_rf.argmax(1)).tolist()}
    res["rf_importance"] = dict(zip(M.FEATURES, rf.feature_importances_.round(4).tolist()))

    res["snr_sweep"] = {"snr_db": SNR_SWEEP, "CNN (images)": [], "RF (features)": []}
    for s in SNR_SWEEP:
        X, V, Fe, y = sweep[int(s)]
        res["snr_sweep"]["CNN (images)"].append(float((cnn_proba(net, X, V).argmax(1) == y).mean()))
        res["snr_sweep"]["RF (features)"].append(float((rf.predict(Fe) == y).mean()))

    # out-of-distribution: fixed-wing drone never seen in training
    Po = cnn_proba(net, Xo, Vo)
    thr = float(np.quantile(P_cnn.max(1), 0.05))   # keep 95 % of in-distribution
    res["ood"] = {"predicted_as": {C[i]: float(np.mean(Po.argmax(1) == i)) for i in range(len(C))},
                  "mean_max_softmax_ood": float(Po.max(1).mean()),
                  "mean_max_softmax_in": float(P_cnn.max(1).mean()),
                  "threshold_95pct_in": thr,
                  "ood_flagged_frac": float(np.mean(Po.max(1) < thr)),
                  "rf_predicted_as": {C[i]: float(np.mean(rf.predict(Fo) == i)) for i in range(len(C))}}

    # data efficiency
    res["data_eff"] = {"n_per_class": [], "CNN (images)": [], "RF (features)": []}
    for n in ([30, 60, 120] if a.quick else [100, 300, 1200]):
        idx = np.concatenate([np.arange(j * n_tr, j * n_tr + n) for j in range(len(C))])
        if n == n_tr:
            acc_c = res["acc"]["CNN (images)"]
        else:
            neta, _ = train_cnn(Xtr[idx], Vtr[idx], ytr[idx], Xva, Vva, yva, ep, seed=1, log=lambda *x, **k: None)
            acc_c = float((cnn_proba(neta, Xte, Vte).argmax(1) == yte).mean())
        acc_r = float((rf_fit(Ftr[idx], ytr[idx]).predict(Fte) == yte).mean())
        res["data_eff"]["n_per_class"].append(n)
        res["data_eff"]["CNN (images)"].append(acc_c)
        res["data_eff"]["RF (features)"].append(acc_r)

    # parity + timing of the deployed NumPy model
    cnp = ClassifierNP()
    p_np = np.stack([cnp.proba(Xte[i].astype(np.float32), Vte[i]) for i in range(50)])
    res["numpy_parity_max_abs"] = float(np.abs(p_np - P_cnn[:50]).max())
    t1 = time.time()
    for i in range(50):
        cnp.proba(Xte[i].astype(np.float32), Vte[i])
    res["timing_ms"] = {"CNN (NumPy)": (time.time() - t1) / 50 * 1e3}
    rf.n_jobs = 1
    t1 = time.time()
    for i in range(50):
        rf.predict_proba(Fte[i:i + 1])
    res["timing_ms"]["RF (features, sklearn)"] = (time.time() - t1) / 50 * 1e3
    rng = np.random.default_rng(0)
    t1 = time.time()
    for i in range(20):
        x, m = M.signature("drone", rng, 5.0)
        M.images(x, m["v"])
    res["timing_ms"]["signature->image"] = (time.time() - t1) / 20 * 1e3

    save_json(res, "classification.json")
    plots(res, Xte, yte)
    print(res["acc"], res["snr_sweep"], res["ood"], res["data_eff"], res["timing_ms"],
          res["numpy_parity_max_abs"], sep="\n")


def plots(res, Xte, yte):
    C = res["classes"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, k in zip(axs, ("RF (features)", "CNN (images)")):
        cm = np.array(res["confusion"][k], float)
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(C)):
            for j in range(len(C)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.6 else "black", fontsize=9)
        ax.set_xticks(range(len(C)), C)
        ax.set_yticks(range(len(C)), C)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{k}: accuracy {res['acc'][k] * 100:.1f} %")
        ax.grid(False)
    savefig(fig, "cls_confusion.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    sw = res["snr_sweep"]
    for k in ("RF (features)", "CNN (images)"):
        axs[0].plot(sw["snr_db"], np.array(sw[k]) * 100, "o-", color=COL[k], label=k)
        axs[1].plot(res["data_eff"]["n_per_class"], np.array(res["data_eff"][k]) * 100, "o-", color=COL[k], label=k)
    axs[0].set_xlabel("Per-pulse SNR [dB]")
    axs[0].set_ylabel("Accuracy [%]")
    axs[0].set_title("Accuracy vs SNR (4 classes)")
    axs[0].axhline(25, color="k", ls=":", lw=1)
    axs[1].set_xscale("log")
    axs[1].set_xticks(res["data_eff"]["n_per_class"], [str(n) for n in res["data_eff"]["n_per_class"]])
    axs[1].minorticks_off()
    axs[1].set_xlabel("Training samples per class")
    axs[1].set_ylabel("Accuracy [%]")
    axs[1].set_title("Data efficiency")
    axs[0].legend()
    savefig(fig, "cls_snr_data.png")
    if Xte is None:
        return

    fig, axs = plt.subplots(2, 4, figsize=(12, 5))
    for j, c in enumerate(C):
        i = int(np.nonzero(yte == j)[0][3])
        axs[0, j].imshow(Xte[i][0].astype(float), aspect="auto", origin="lower",
                         extent=[0, 0.9, M.wide_axis()[0], M.wide_axis()[-1]], cmap="magma")
        axs[1, j].imshow(Xte[i][1].astype(float), aspect="auto", origin="lower",
                         extent=[0, 0.9, M.zoom_axis()[0], M.zoom_axis()[-1]], cmap="magma")
        axs[0, j].set_title(c)
        for ax in axs[:, j]:
            ax.grid(False)
        axs[1, j].set_xlabel("time [s]")
    axs[0, 0].set_ylabel("wide band\nvelocity [m/s]")
    axs[1, 0].set_ylabel("zoom band (body-centred)\nrel. velocity [m/s]")
    savefig(fig, "cls_examples.png")


if __name__ == "__main__":
    main()
