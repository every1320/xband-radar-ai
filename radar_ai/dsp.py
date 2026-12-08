"""Classical radar signal processing: RD processing, CFAR, DOA, CRB."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import DEFAULT, RadarConfig

# ---------------------------------------------------------------- RD processing


def range_doppler(cube: np.ndarray, cfg: RadarConfig = DEFAULT) -> np.ndarray:
    """Windowed 2-D FFT. Output (n_virt, n_loops, n_samples), Doppler fft-shifted,
    scaled so that white noise of unit power per sample has unit power per cell."""
    wr = np.hanning(cfg.n_samples)
    wd = np.hanning(cfg.n_loops)
    scale = 1.0 / np.sqrt((wr ** 2).sum() * (wd ** 2).sum())
    x = cube * (wd[None, :, None] * wr[None, None, :])
    rd = np.fft.fft(np.fft.fft(x, axis=2), axis=1)
    rd = np.fft.fftshift(rd, axes=1) * scale
    return rd.astype(np.complex64)


def static_clutter_removal(cube: np.ndarray) -> np.ndarray:
    """Subtract the slow-time mean per channel and fast-time sample (zero-Doppler
    notch). Standard first step in FMCW surveillance processing; it removes
    stationary clutter but also attenuates targets with |v| < ~v_res/2."""
    return cube - cube.mean(axis=1, keepdims=True)


def nci(rd: np.ndarray) -> np.ndarray:
    """Non-coherent integration over virtual channels (noise mean = 1)."""
    return np.mean(np.abs(rd) ** 2, axis=0).astype(np.float32)


def tdm_compensate(snap: np.ndarray, dop_bin: float, cfg: RadarConfig = DEFAULT) -> np.ndarray:
    """Remove the Doppler-induced phase ramp between TDM transmitters."""
    v = (dop_bin - cfg.n_loops // 2) * cfg.v_res
    fd = 2 * v / cfg.wavelength
    return snap * np.exp(-1j * 2 * np.pi * fd * cfg.virt_tx * cfg.t_chirp)


# ------------------------------------------------------------------------ CFAR


def _pad(P, pd, pr):
    """Wrap in Doppler (circular FFT axis), reflect in range."""
    P = np.pad(P, ((pd, pd), (0, 0)), mode="wrap")
    return np.pad(P, ((0, 0), (pr, pr)), mode="reflect")


def _box_sum(P, hd, hr):
    """Sum over a (2hd+1) x (2hr+1) box centred on each cell."""
    Q = _pad(P.astype(np.float64), hd, hr)
    s = ndimage.uniform_filter(Q, size=(2 * hd + 1, 2 * hr + 1), mode="constant")
    s *= (2 * hd + 1) * (2 * hr + 1)
    return s[hd:-hd or None, hr:-hr or None]


def ca_cfar_score(P: np.ndarray, guard=(2, 2), train=(4, 8)) -> np.ndarray:
    """2-D cell-averaging CFAR. Returns CUT / noise-estimate (threshold on this)."""
    gd, gr = guard
    td, tr = train
    outer = _box_sum(P, gd + td, gr + tr)
    inner = _box_sum(P, gd, gr)
    n = (2 * (gd + td) + 1) * (2 * (gr + tr) + 1) - (2 * gd + 1) * (2 * gr + 1)
    noise = (outer - inner) / n
    return (P / np.maximum(noise, 1e-12)).astype(np.float32)


def os_cfar_score(P: np.ndarray, guard=(1, 2), train=(3, 8), k_frac=0.75) -> np.ndarray:
    """2-D ordered-statistic CFAR (robust to clutter edges / interfering targets)."""
    gd, gr = guard
    td, tr = train
    hd, hr = gd + td, gr + tr
    fp = np.ones((2 * hd + 1, 2 * hr + 1), bool)
    fp[td:td + 2 * gd + 1, tr:tr + 2 * gr + 1] = False
    n = int(fp.sum())
    rank = int(round(k_frac * n)) - 1
    Q = _pad(P.astype(np.float32), hd, hr)
    est = ndimage.rank_filter(Q, rank=rank, footprint=fp, mode="constant")
    est = est[hd:-hd, hr:-hr]
    return (P / np.maximum(est, 1e-12)).astype(np.float32)


def local_max_mask(S: np.ndarray, size=(3, 3)) -> np.ndarray:
    Q = _pad(S, size[0] // 2, size[1] // 2)
    mx = ndimage.maximum_filter(Q, size=size, mode="constant")
    mx = mx[size[0] // 2:-(size[0] // 2), size[1] // 2:-(size[1] // 2)]
    return S >= mx


def detections_from_score(S: np.ndarray, thr: float, max_n: int = 50):
    """Peak-grouped detections (local maxima above threshold)."""
    m = (S >= thr) & local_max_mask(S)
    d, r = np.nonzero(m)
    order = np.argsort(-S[d, r])[:max_n]
    return [(int(d[i]), int(r[i]), float(S[d[i], r[i]])) for i in order]


# ------------------------------------------------------------------------- DOA

ANG_GRID_FINE = np.arange(-60.0, 60.0001, 0.05)


def _steer(pos, theta_deg):
    return np.exp(1j * np.pi * np.outer(pos, np.sin(np.radians(theta_deg))))


def bartlett_spectrum(y: np.ndarray, pos: np.ndarray, grid=ANG_GRID_FINE, mask=None) -> np.ndarray:
    A = _steer(pos, grid)
    if mask is not None:
        A = A * mask[:, None]
    return np.abs(A.conj().T @ y) ** 2


def fbss_music_spectrum(y: np.ndarray, k: int, sub: int = 20, grid=ANG_GRID_FINE) -> np.ndarray:
    """Single-snapshot MUSIC with forward-backward spatial smoothing (ULA)."""
    n = y.size
    L = n - sub + 1
    X = np.stack([y[i:i + sub] for i in range(L)], axis=1)       # (sub, L)
    R = X @ X.conj().T / L
    J = np.eye(sub)[::-1]
    R = 0.5 * (R + J @ R.conj() @ J)
    w, V = np.linalg.eigh(R)
    En = V[:, : sub - k]
    A = _steer(np.arange(sub), grid)
    den = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    return 1.0 / np.maximum(den, 1e-12)


def pick_peaks(spec: np.ndarray, grid: np.ndarray, k: int, interp: bool = True) -> np.ndarray:
    """Top-k local maxima with parabolic refinement. Returns sorted angles."""
    s = spec
    lm = np.nonzero((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]))[0] + 1
    if lm.size == 0:
        lm = np.array([int(np.argmax(s))])
    top = lm[np.argsort(-s[lm])[:k]]
    out = []
    step = grid[1] - grid[0]
    for i in top:
        a = grid[i]
        if interp and 0 < i < len(s) - 1:
            y0, y1, y2 = s[i - 1], s[i], s[i + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                a = a + 0.5 * (y0 - y2) / den * step
        out.append(a)
    while len(out) < k:          # fewer peaks than sources: duplicate strongest
        out.append(out[0])
    return np.sort(np.array(out))


def crb_single_deg(snr_db, n: int, theta_deg: float = 0.0) -> np.ndarray:
    """Deterministic CRB (std, deg) for one source, one snapshot, ULA d=lambda/2."""
    snr = 10 ** (np.asarray(snr_db) / 10)
    var_u = 6.0 / (np.pi ** 2 * snr * n * (n ** 2 - 1))
    return np.degrees(np.sqrt(var_u) / np.cos(np.radians(theta_deg)))
