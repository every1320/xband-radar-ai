"""DOA module: snapshot generation, label spectra and estimator wrappers.

All estimators work on ONE snapshot (one detected Range-Doppler cell across the
32 virtual channels), which is the realistic situation for a scanning-free
FMCW MIMO radar: a frame gives one snapshot per target.
"""
from __future__ import annotations

import numpy as np

from . import dsp
from .array import ArrayModel

GRID = np.arange(-60.0, 60.0001, 0.25)     # DL output grid (481 bins)
SIGMA_LABEL = 0.35                          # deg, Gaussian label width
ANG_LIM = 55.0


def draw_angles(rng, n: int, k: int, sep=None, ang_lim=ANG_LIM):
    """Return (n, k) angles. k=2: separation either given or drawn
    (50 % in 0.5-8 deg 'hard' region, 50 % in 8-60 deg)."""
    if k == 1:
        return rng.uniform(-ang_lim, ang_lim, (n, 1))
    if k == 2:
        if sep is None:
            hard = rng.random(n) < 0.5
            s = np.where(hard, rng.uniform(0.5, 8.0, n), rng.uniform(8.0, 60.0, n))
        else:
            s = np.full(n, float(sep))
        c = rng.uniform(-ang_lim + s / 2, ang_lim - s / 2)
        return np.stack([c - s / 2, c + s / 2], 1)
    # k == 3 (evaluation only): equally spaced triplet
    s = np.full(n, 8.0 if sep is None else float(sep))
    c = rng.uniform(-ang_lim + s, ang_lim - s)
    return np.stack([c - s, c, c + s], 1)


def make_snapshots(rng, array: ArrayModel, angles: np.ndarray, snr_db, power_ratio_db=None):
    """angles (n, k). snr_db: scalar or (n,) per-element SNR of the strongest source.
    power_ratio_db: (n, k) relative powers (0 for strongest)."""
    n, k = angles.shape
    A = array.steering(angles.ravel()).T.reshape(n, k, -1)          # (n, k, N)
    if power_ratio_db is None:
        power_ratio_db = np.zeros((n, k))
    amp = 10 ** (power_ratio_db / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, k)))
    Y = np.einsum("nk,nkm->nm", amp, A)
    sig = 10 ** (-np.broadcast_to(np.asarray(snr_db, float), (n,)) / 20)
    N = A.shape[2]
    Y += sig[:, None] * (rng.standard_normal((n, N)) + 1j * rng.standard_normal((n, N))) / np.sqrt(2)
    return Y


def training_batch(rng, array: ArrayModel, n: int, snr=(-5.0, 30.0), p_two=0.6,
                   perturb: float = 0.0):
    """Mixed 1-/2-source batch with label spectra on GRID.
    perturb: relative random error added to the unit's steering (models the
    imperfection of the calibration data the network is trained on)."""
    n2 = int(round(n * p_two))
    out_Y, out_L = [], []
    for k, m in ((1, n - n2), (2, n2)):
        if m == 0:
            continue
        ang = draw_angles(rng, m, k)
        pr = np.zeros((m, k))
        if k == 2:
            pr[np.arange(m), rng.integers(0, 2, m)] = rng.uniform(-6, 0, m)   # weaker source
        Y = make_snapshots(rng, array, ang, rng.uniform(*snr, m), pr)
        if perturb > 0:
            e = 1 + perturb * (rng.standard_normal(Y.shape[1]) + 1j * rng.standard_normal(Y.shape[1]))
            Y = Y * e[None, :]
        L = np.exp(-0.5 * ((GRID[None, None, :] - ang[:, :, None]) / SIGMA_LABEL) ** 2).max(1)
        out_Y.append(Y)
        out_L.append(L)
    return np.concatenate(out_Y), np.concatenate(out_L).astype(np.float32)


def features(Y):
    """Phase-invariant single-snapshot features: upper triangle (incl. diagonal) of
    the normalised outer product y y^H -> 32 + 2*496 = 1024 real values.
    The unknown global (source) phase cancels, which an MLP cannot learn easily."""
    Y = np.atleast_2d(Y)
    Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    n = Y.shape[1]
    iu = np.triu_indices(n, 1)
    R = Y[:, :, None] * Y[:, None, :].conj()
    d = np.real(np.einsum("bii->bi", R)) * n
    off = R[:, iu[0], iu[1]] * n
    return np.concatenate([d, off.real, off.imag], axis=1).astype(np.float32)


# ------------------------------------------------------------------ estimators
def boresight_calibration(rng, array: ArrayModel, snr_db=30.0, n_avg=200):
    """Classical one-point far-field calibration: measure a source at 0 deg and
    derive a per-channel complex correction (cannot capture angle-dependent
    mutual coupling)."""
    Y = make_snapshots(rng, array, np.zeros((n_avg, 1)), snr_db)
    g = Y.mean(0)                       # ideal steering at 0 deg is all-ones
    ok = np.abs(g) > 0.2 * np.median(np.abs(g))
    corr = np.zeros_like(g)
    corr[ok] = 1.0 / g[ok]
    return corr, ok.astype(float)


def est_fft(y, k, pos, corr=None, mask=None):
    if corr is not None:
        y = y * corr
    return dsp.pick_peaks(dsp.bartlett_spectrum(y, pos, mask=mask), dsp.ANG_GRID_FINE, k)


def est_music(y, k, corr=None, sub=20):
    if corr is not None:
        y = y * corr
    return dsp.pick_peaks(dsp.fbss_music_spectrum(y, k, sub), dsp.ANG_GRID_FINE, k)


def calibration_table(rng, array: ArrayModel, step=0.1, snr_db=30.0, n_avg=50):
    """Full chamber calibration: measured steering vectors on a fine angle grid."""
    grid = np.arange(-60.0, 60.0001, step)
    D = np.zeros((array.n, grid.size), complex)
    for i0 in range(0, grid.size, 200):
        g = grid[i0:i0 + 200]
        A_ = array.steering(g)
        noise = (rng.standard_normal((n_avg,) + A_.shape) + 1j * rng.standard_normal((n_avg,) + A_.shape))
        D[:, i0:i0 + 200] = A_ + noise.mean(0) / np.sqrt(2) * 10 ** (-snr_db / 20)
    return grid, D


def est_dml_ap(y, k, D, grid, n_iter=4):
    """Deterministic ML via alternating projection on a (measured) manifold table,
    initialised greedily (OMP-like). Strongest classical baseline that uses the
    same information as the unit-trained network (full calibration)."""
    Dn = D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)

    def best(others):
        if others:
            Q, _ = np.linalg.qr(Dn[:, others])
            Dp = Dn - Q @ (Q.conj().T @ Dn)
            yp = y - Q @ (Q.conj().T @ y)
        else:
            Dp, yp = Dn, y
        m = np.abs(Dp.conj().T @ yp) ** 2 / np.maximum(np.sum(np.abs(Dp) ** 2, 0), 1e-9)
        for o in others:                                     # forbid duplicates
            m[max(o - 2, 0):o + 3] = 0
        return int(np.argmax(m)), m

    idx = []
    for _ in range(k):
        idx.append(best(idx)[0])
    for _ in range(n_iter if k > 1 else 0):
        for i in range(k):
            idx[i] = best(idx[:i] + idx[i + 1:])[0]
    out = []
    step = grid[1] - grid[0]
    for i in range(k):
        j, m = best(idx[:i] + idx[i + 1:])
        a = grid[j]
        if 0 < j < len(m) - 1:
            den = m[j - 1] - 2 * m[j] + m[j + 1]
            if den != 0:
                a += 0.5 * (m[j - 1] - m[j + 1]) / den * step
        out.append(a)
    return np.sort(np.array(out))


def est_dl_batch(model, Y, k):
    S = model.spectrum(Y)
    return np.stack([dsp.pick_peaks(s, GRID, k) for s in S])


def match_error(est, true):
    """Sorted matching (sources are sorted by angle)."""
    return np.sort(est) - np.sort(true)


def est_dml_batch(Y, k, D, grid, n_iter=4):
    """The same alternating-projection ML as est_dml_ap (k <= 2), vectorised over snapshots.

    With one source fixed, the projection has a closed form in the correlations d^H y and D^H D, so the table products are
    computed once. Use this version for a like-for-like speed comparison with the batched network."""
    if k > 2:
        raise ValueError("est_dml_batch supports k <= 2")
    Dn = (D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)).astype(np.complex64)
    B = np.atleast_2d(Y).astype(np.complex64) @ Dn.conj()                       # (n, G)
    r = np.arange(len(B))
    P = np.abs(B) ** 2
    if k == 1:
        cand = [(P.argmax(1), P)]
    else:
        G = Dn.conj().T @ Dn

        def cost(o):                                                            # likelihood with source o projected out
            h = G[:, o].T
            m = np.abs(B - h * B[r, o][:, None]) ** 2 / np.maximum(1 - np.abs(h) ** 2, 1e-9)
            for q in range(-2, 3):                                              # forbid duplicates
                m[r, np.clip(o + q, 0, len(grid) - 1)] = 0
            return m

        i = P.argmax(1)
        j = cost(i).argmax(1)
        for _ in range(n_iter):
            i = cost(j).argmax(1)
            j = cost(i).argmax(1)
        cand = [(i, cost(j)), (j, cost(i))]
    out = []
    for a, m in cand:
        a = np.clip(a, 1, len(grid) - 2)
        y0, y1, y2 = m[r, a - 1], m[r, a], m[r, a + 1]
        den = y0 - 2 * y1 + y2
        out.append(grid[a] + np.where(den != 0, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0) * (grid[1] - grid[0]))
    return np.sort(np.stack(out, 1), 1)
