"""Dependency-free NumPy inference for the three trained networks.

Training uses PyTorch (see radar_ai/models_torch.py), but the dashboard and the
end-to-end pipeline run on NumPy only, so the app can be deployed without a
~700 MB PyTorch install. tests/test_numpy_parity.py checks numerical parity.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def _relu(x):
    return np.maximum(x, 0.0)


def conv2d(x, w, b, dil=1):
    """x: (C, H, W) already padded; w: (O, C, 3, 3); valid conv with dilation."""
    O, C, kh, kw = w.shape
    eh, ew = dil * (kh - 1) + 1, dil * (kw - 1) + 1
    win = sliding_window_view(x, (eh, ew), axis=(1, 2))[:, :, :, ::dil, ::dil]  # C,H',W',kh,kw
    out = np.einsum("chwij,ocij->ohw", win, w, optimize=True)
    return out + b[:, None, None]


def pad_det(x, p):
    """Circular in Doppler (axis 1), edge in range (axis 2)."""
    x = np.pad(x, ((0, 0), (p, p), (0, 0)), mode="wrap")
    return np.pad(x, ((0, 0), (0, 0), (p, p)), mode="edge")


# ------------------------------------------------------------------ detection
class DetectorNP:
    def __init__(self, path=MODEL_DIR / "detector.npz"):
        z = np.load(path)
        self.dils = list(z["dils"])
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(len(self.dils))]
        self.wo, self.bo = z["wo"], z["bo"]

    @staticmethod
    def preprocess(P):
        med = np.median(P)
        return np.clip(np.log10(np.maximum(P, 1e-6) / med), -1.0, 7.0).astype(np.float32)

    def logits(self, P):
        x = self.preprocess(P)[None]
        for (w, b), d in zip(self.layers, self.dils):
            x = _relu(conv2d(pad_det(x, int(d)), w, b, int(d)))
        y = np.einsum("chw,oc->ohw", x, self.wo[:, :, 0, 0]) + self.bo[:, None, None]
        return y[0]

    def score(self, P):
        return 1.0 / (1.0 + np.exp(-self.logits(P)))


# ------------------------------------------------------------------------ DOA
class DoaNP:
    def __init__(self, path=MODEL_DIR / "doa_ideal.npz"):
        z = np.load(path)
        n = int(z["n_layers"])
        self.W = [z[f"w{i}"] for i in range(n)]
        self.B = [z[f"b{i}"] for i in range(n)]
        self.grid = z["grid"]

    @staticmethod
    def features(Y):
        """Same as radar_ai.doa.features (phase-invariant outer-product features)."""
        Y = np.atleast_2d(Y)
        Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
        n = Y.shape[1]
        iu = np.triu_indices(n, 1)
        R = Y[:, :, None] * Y[:, None, :].conj()
        d = np.real(np.einsum("bii->bi", R)) * n
        off = R[:, iu[0], iu[1]] * n
        return np.concatenate([d, off.real, off.imag], axis=1).astype(np.float32)

    def logits(self, Y):
        h = self.features(Y)
        for i, (w, b) in enumerate(zip(self.W, self.B)):
            h = h @ w.T + b
            if i < len(self.W) - 1:
                h = _relu(h)
        return h

    def spectrum(self, Y):
        return 1.0 / (1.0 + np.exp(-self.logits(Y)))


# ---------------------------------------------------------------- classifier
def maxpool2(x):
    C, H, W = x.shape
    return x[:, : H // 2 * 2, : W // 2 * 2].reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))


def avgpool_to(x, out=2):
    C, H, W = x.shape
    return x.reshape(C, out, H // out, out, W // out).mean(axis=(2, 4))


class ClassifierNP:
    def __init__(self, path=MODEL_DIR / "classifier.npz"):
        z = np.load(path)
        self.convs = [(z[f"cw{i}"], z[f"cb{i}"]) for i in range(int(z["n_conv"]))]
        self.f1w, self.f1b, self.f2w, self.f2b = z["f1w"], z["f1b"], z["f2w"], z["f2b"]
        self.classes = [str(c) for c in z["classes"]]
        self.speed_scale = float(z["speed_scale"])

    def logits(self, img, speed):
        x = img.astype(np.float32)
        for w, b in self.convs:
            x = np.pad(x, ((0, 0), (1, 1), (1, 1)))
            x = maxpool2(_relu(conv2d(x, w, b, 1)))
        x = avgpool_to(x, 2).reshape(-1)
        x = np.concatenate([x, [abs(speed) / self.speed_scale]]).astype(np.float32)
        h = _relu(self.f1w @ x + self.f1b)
        return self.f2w @ h + self.f2b

    def proba(self, img, speed):
        z = self.logits(img, speed)
        e = np.exp(z - z.max())
        return e / e.sum()
