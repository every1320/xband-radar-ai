"""Raw-ADC (beat-signal) simulator for the X-band FMCW TDM-MIMO radar.

Output cube shape: (n_virt, n_loops, n_samples), complex64, with unit-power
complex white noise per sample. Target and clutter amplitudes are specified as
per-channel Range-Doppler SNR/CNR (on-bin peak after windowed 2-D FFT), which is
the quantity a detector actually sees.

Sign convention: positive radial velocity = receding target.
Not modelled (stated limitations): range migration within one CPI (< 0.5 m),
antenna element pattern, multipath, phase noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array import ArrayModel
from .config import C0, DEFAULT, RadarConfig


@dataclass
class PointTarget:
    r: float                 # range [m]
    v: float                 # radial velocity [m/s], + receding
    az: float                # azimuth [deg]
    snr_db: float            # per-channel RD on-bin SNR [dB]
    label: str = "target"
    phase: float | None = None


@dataclass
class ClutterSpec:
    """Ground clutter + optional moving (rain/chaff-like) clutter patch."""
    cnr0_db: float = 40.0            # ground CNR at r0 [dB], per channel, RD domain
    r0: float = 20.0                 # reference range [m]
    r_exp: float = 3.0               # CNR ~ r^-r_exp
    r_cut: float = 250.0             # radar horizon / shadowing cut-off [m]
    sigma_v: float = 0.2             # wind-induced spectral spread [m/s]
    shape: float = 1.5               # K-distribution texture shape (gamma)
    n_discretes: int = 3             # strong point clutter (buildings, poles)
    discrete_cnr_db: tuple = (30.0, 50.0)
    patch: dict | None = None        # {r1, r2, v, sigma_v, cnr_db}
    n_angles: int = 3                # angular components per range bin
    seed_angles: bool = True


def _win_gain(n: int) -> tuple[np.ndarray, float, float]:
    w = np.hanning(n).astype(np.float64)
    return w, w.sum(), (w ** 2).sum()


class FMCWSimulator:
    def __init__(self, cfg: RadarConfig = DEFAULT, array: ArrayModel | None = None):
        self.cfg = cfg
        self.array = array or ArrayModel(cfg)
        self.wr, self.sr, self.sr2 = _win_gain(cfg.n_samples)
        self.wd, self.sd, self.sd2 = _win_gain(cfg.n_loops)
        # amplitude that produces 0 dB on-bin RD SNR with unit noise
        self.a0 = np.sqrt(self.sr2 * self.sd2) / (self.sr * self.sd)
        self.n_idx = np.arange(cfg.n_samples)
        self.m_idx = np.arange(cfg.n_loops)

    # ------------------------------------------------------------ components
    def noise(self, rng) -> np.ndarray:
        c = self.cfg
        shape = (c.n_virt, c.n_loops, c.n_samples)
        return ((rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
                / np.sqrt(2)).astype(np.complex64)

    def targets(self, targets: list[PointTarget], rng) -> np.ndarray:
        c = self.cfg
        cube = np.zeros((c.n_virt, c.n_loops, c.n_samples), np.complex64)
        lam = c.wavelength
        for t in targets:
            amp = self.a0 * 10 ** (t.snr_db / 20)
            ph0 = rng.uniform(0, 2 * np.pi) if t.phase is None else t.phase
            fd = 2 * t.v / lam
            fb = 2 * c.slope * t.r / C0 + fd                     # beat freq (incl. coupling)
            fast = np.exp(1j * 2 * np.pi * fb * self.n_idx / c.fs)
            # slow time incl. TDM offset of each Tx inside the loop
            ts = (self.m_idx[None, :] * c.t_loop
                  + c.virt_tx[:, None] * c.t_chirp)              # (n_virt, n_loops)
            slow = np.exp(1j * 2 * np.pi * fd * ts)
            steer = self.array.steering(t.az)[:, 0]                # (n_virt,)
            cs = (amp * np.exp(1j * ph0) * steer)[:, None] * slow
            cube += (cs[:, :, None] * fast[None, None, :]).astype(np.complex64)
        return cube

    def clutter(self, spec: ClutterSpec, rng) -> np.ndarray:
        """Distributed clutter generated on integer range bins (range-compressed
        domain) and transformed back to fast time, so that the normal windowed
        FFT processing produces correct range/Doppler sidelobes."""
        c = self.cfg
        nr, nd, nv = c.n_samples, c.n_loops, c.n_virt
        rbin = np.arange(nr) * c.range_res
        r_eff = np.maximum(rbin, spec.r0 * 0.5)
        cnr = 10 ** (spec.cnr0_db / 10) * (spec.r0 / r_eff) ** spec.r_exp
        cnr[rbin > spec.r_cut] = 0.0
        cnr[0] = 0.0
        texture = rng.gamma(spec.shape, 1.0 / spec.shape, nr)    # K-distribution texture
        p = cnr * texture
        p_disc = np.zeros(nr)                       # stationary discretes (no wind spread)
        for _ in range(spec.n_discretes):
            k = rng.integers(10, int(min(spec.r_cut, c.r_max - 5) / c.range_res))
            p_disc[k] += 10 ** (rng.uniform(*spec.discrete_cnr_db) / 10)

        f = np.fft.fftfreq(nd, d=c.t_loop)                       # Doppler freq of slow bins
        lam = c.wavelength

        def slow_process(npow, vmean, sv):
            """Unit-power Gaussian process with Gaussian Doppler spectrum."""
            fm, sf = 2 * vmean / lam, max(2 * sv / lam, 1e-3)
            df = (f[None, :] - fm + 0.5 / c.t_loop) % (1 / c.t_loop) - 0.5 / c.t_loop
            S = np.exp(-0.5 * (df / sf) ** 2)
            S /= S.sum(axis=1, keepdims=True)
            z = (rng.standard_normal((npow, nd)) + 1j * rng.standard_normal((npow, nd))) / np.sqrt(2)
            return np.fft.ifft(np.sqrt(S) * z, axis=1) * nd            # (npow, nd) unit power

        C = np.zeros((nv, nd, nr), np.complex128)
        for pw, sv in ((p, spec.sigma_v), (p_disc, 0.0)):
            active = np.nonzero(pw > 0)[0]
            if not active.size:
                continue
            na = spec.n_angles
            for q in range(na):
                proc = slow_process(active.size, 0.0, sv)                    # (A, nd)
                ang = rng.uniform(-60, 60, active.size)
                st = self.array.steering(ang)                                # (nv, A)
                amp = self.a0 * np.sqrt(pw[active] / na)
                C[:, :, active] += st[:, None, :] * (amp[:, None] * proc).T[None, :, :]
        if spec.patch:
            pt = spec.patch
            k1 = int(pt["r1"] / c.range_res)
            k2 = int(pt["r2"] / c.range_res)
            idx = np.arange(max(k1, 1), min(k2, nr))
            if idx.size:
                taper = np.hanning(idx.size + 2)[1:-1] ** 0.5
                pc = 10 ** (pt["cnr_db"] / 10) * taper * rng.gamma(4, 0.25, idx.size)
                for q in range(spec.n_angles):
                    proc = slow_process(idx.size, pt["v"], pt["sigma_v"])
                    ang = rng.uniform(-60, 60, idx.size)
                    st = self.array.steering(ang)
                    amp = self.a0 * np.sqrt(pc / spec.n_angles)
                    C[:, :, idx] += st[:, None, :] * (amp[:, None] * proc).T[None, :, :]
        # range bins -> fast time (on-bin tones)
        return (np.fft.ifft(C, axis=2) * nr).astype(np.complex64)

    # ---------------------------------------------------------------- frame
    def frame(self, targets: list[PointTarget], clutter: ClutterSpec | None,
              rng, noise: bool = True) -> np.ndarray:
        cube = self.targets(targets, rng)
        if noise:
            cube += self.noise(rng)
        if clutter is not None:
            cube += self.clutter(clutter, rng)
        return cube

    # ------------------------------------------------------------- mapping
    def target_cell(self, t: PointTarget) -> tuple[float, float]:
        """Fractional (doppler_bin, range_bin) of a target in the shifted RD map."""
        c = self.cfg
        fd = 2 * t.v / c.wavelength
        rb = (2 * c.slope * t.r / C0 + fd) / c.fs * c.n_samples
        db = t.v / c.v_res + c.n_loops // 2
        db = db % c.n_loops
        return db, rb
