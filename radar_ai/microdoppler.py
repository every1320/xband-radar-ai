"""Micro-Doppler signatures (track-dwell mode) and two-scale spectrogram images.

Kinematic target models (slow-time complex baseband at the target range cell):
  drone   - multirotor: body + 4/6/8 rotors, blade returns after V.C. Chen's
            rotating-blade model (sinc-weighted flashes)
  bird    - body + flapping wings (distributed scatterers), optional flap-gliding
  human   - torso/head/arms/thighs/feet with gait-cycle kinematics
  vehicle - extended rigid body with scintillation + rotating wheel rims
  fixed-wing drone (out-of-distribution test only) - pusher propeller

These are simplified, physics-based models intended to reproduce the features a
classifier uses (blade flashes, wing-beat and gait periodicity, Doppler extent).
They are not measured data; see the report for the sim-to-real limitation.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from .config import DEFAULT, RadarConfig

CLASSES = ["drone", "bird", "human", "vehicle"]
IMG = 64
ZOOM_DECIM = 16


def _sinc(x):
    return np.sinc(x / np.pi)       # sin(x)/x


def _drone(rng, t, k, v):
    x = np.zeros_like(t, dtype=complex)
    n_rot = rng.choice([4, 6, 8], p=[0.6, 0.3, 0.1])
    n_bl = 2 if rng.random() < 0.85 else 3
    L = rng.uniform(0.06, 0.20)
    beta = np.radians(rng.uniform(0, 50))
    f0 = rng.uniform(70, 140)
    sway = rng.uniform(0.01, 0.06) * np.sin(2 * np.pi * rng.uniform(0.3, 2.0) * t + rng.uniform(0, 6.3))
    body = np.exp(1j * k * (v * t + sway))
    x += 1.0 * body
    amp_b = rng.uniform(0.2, 0.6) * (L / 0.12)
    for _ in range(n_rot):
        fr = f0 * rng.uniform(0.92, 1.08)
        ph0 = rng.uniform(0, 2 * np.pi)
        cst = np.exp(1j * rng.uniform(0, 2 * np.pi))
        for b in range(n_bl):
            phi = 2 * np.pi * fr * t + ph0 + 2 * np.pi * b / n_bl
            arg = k * L / 2 * np.cos(beta) * np.cos(phi)
            x += amp_b * cst * _sinc(arg) * np.exp(1j * arg) * body
    return x, dict(n_rotors=int(n_rot), blade_len=L, rot_hz=f0)


def _bird(rng, t, k, v):
    Lw = rng.uniform(0.15, 0.6)
    f = float(np.clip(rng.normal(1.6 / Lw, 1.0), 2.5, 12.0))
    psi0 = np.radians(rng.uniform(30, 60))
    gam = np.radians(rng.uniform(0, 70))
    psi = psi0 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
    if rng.random() < 0.4:                               # flap-gliding
        burst = rng.uniform(0.25, 0.6)
        gap = rng.uniform(0.15, 0.5)
        on = ((t + rng.uniform(0, 1)) % (burst + gap)) < burst
        env = signal.convolve(on.astype(float), np.hanning(401) / np.hanning(401).sum(), mode="same")
        psi = psi * env
    heave = rng.uniform(0.005, 0.03) * np.sin(2 * np.pi * 2 * f * t)
    body = np.exp(1j * k * (v * t + heave))
    x = 1.0 * body
    aw = rng.uniform(0.2, 0.7) / 4
    for side in (-1, 1):
        for i in range(1, 5):
            rho = Lw * i / 4
            dr = rho * np.sin(psi) * np.cos(gam)
            x = x + aw * np.exp(1j * rng.uniform(0, 6.3)) * body * np.exp(1j * k * dr)
    return x, dict(wing_len=Lw, flap_hz=f)


def _human(rng, t, k, v):
    run = rng.random() < 0.2
    speed = abs(v)
    fg = 0.8 * np.sqrt(max(speed, 0.3)) * rng.uniform(0.9, 1.1)      # stride frequency
    ph = rng.uniform(0, 2 * np.pi)
    w = 2 * np.pi * fg * t + ph
    torso_d = 0.03 * np.sin(2 * w)
    body = np.exp(1j * k * (v * t + torso_d))
    x = 1.0 * body + 0.3 * np.exp(1j * 1.1) * body
    sgn = np.sign(v) if v != 0 else 1.0
    a_arm = np.clip(0.25 * speed / 1.4, 0.1, 0.5) * (1.6 if run else 1.0)
    a_thigh = 0.2 * (1.3 if run else 1.0)
    a_foot = 0.9 * max(speed, 0.3) / (2 * np.pi * fg)
    for s in (0, np.pi):
        x = x + 0.25 * np.exp(1j * rng.uniform(0, 6.3)) * body * np.exp(1j * k * sgn * a_arm * np.sin(w + s + np.pi))
        x = x + 0.35 * np.exp(1j * rng.uniform(0, 6.3)) * body * np.exp(1j * k * sgn * a_thigh * np.sin(w + s))
        foot = a_foot * (np.sin(w + s) + 0.25 * np.sin(2 * (w + s)))
        x = x + 0.3 * np.exp(1j * rng.uniform(0, 6.3)) * body * np.exp(1j * k * sgn * foot)
    return x, dict(stride_hz=fg, running=bool(run))


def _vehicle(rng, t, k, v):
    acc = rng.uniform(-1.5, 1.5)
    vib = 5e-4 * np.sin(2 * np.pi * rng.uniform(20, 40) * t)
    body = np.exp(1j * k * (v * t + 0.5 * acc * t ** 2 + vib))
    x = np.zeros_like(t, dtype=complex)
    for _ in range(rng.integers(5, 9)):
        sc = 1 + 0.4 * np.sin(2 * np.pi * rng.uniform(0.2, 2.0) * t + rng.uniform(0, 6.3))
        x += rng.uniform(0.3, 1.0) * sc * np.exp(1j * rng.uniform(0, 6.3)) * body
    Rw = rng.uniform(0.3, 0.4)
    om = abs(v) / Rw
    for _ in range(rng.integers(2, 5)):
        for j in range(3):
            dr = np.sign(v) * Rw * np.cos(om * t + rng.uniform(0, 6.3))
            x += rng.uniform(0.04, 0.12) * np.exp(1j * rng.uniform(0, 6.3)) * body * np.exp(1j * k * dr)
    return x, dict(accel=acc)


def _fixed_wing(rng, t, k, v):
    L = rng.uniform(0.10, 0.18)
    fr = rng.uniform(100, 160)
    beta = np.radians(rng.uniform(0, 40))
    body = np.exp(1j * k * v * t)
    x = 1.0 * body
    for b in range(2):
        phi = 2 * np.pi * fr * t + np.pi * b
        arg = k * L / 2 * np.cos(beta) * np.cos(phi)
        x = x + rng.uniform(0.3, 0.8) * _sinc(arg) * np.exp(1j * arg) * body
    return x, dict(blade_len=L, rot_hz=fr)


GEN = {"drone": _drone, "bird": _bird, "human": _human, "vehicle": _vehicle, "fixed_wing": _fixed_wing}


def draw_velocity(rng, cls):
    s = rng.choice([-1, 1])
    if cls == "drone":
        return 0.0 + rng.uniform(-0.5, 0.5) if rng.random() < 0.3 else s * rng.uniform(1, 15)
    if cls == "bird":
        return s * rng.uniform(3, 18)
    if cls == "human":
        sp = rng.uniform(0.6, 2.2) if rng.random() < 0.8 else rng.uniform(2.5, 4.5)
        return s * sp * np.cos(np.radians(rng.uniform(0, 60)))
    if cls == "vehicle":
        return s * rng.uniform(3, 30)
    if cls == "fixed_wing":
        return s * rng.uniform(12, 25)
    raise ValueError(cls)


def signature(cls: str, rng, snr_db: float, v: float | None = None, cfg: RadarConfig = DEFAULT):
    """Complex slow-time signal for one dwell, unit noise power, given per-pulse SNR."""
    t = np.arange(cfg.md_n_pulses) * cfg.md_pri
    k = 4 * np.pi / cfg.wavelength
    if v is None:
        v = draw_velocity(rng, cls)
    x, meta = GEN[cls](rng, t, k, v)
    x = x / np.sqrt(np.mean(np.abs(x) ** 2)) * 10 ** (snr_db / 20)
    x = x + (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)) / np.sqrt(2)
    meta.update(cls=cls, v=v, snr_db=snr_db)
    return x, meta


# ----------------------------------------------------------------- imaging
def _stft_power(x, nper, hop):
    fr = sliding_window_view(x, nper)[::hop] * np.hanning(nper)
    return np.fft.fftshift(np.abs(np.fft.fft(fr, axis=1)) ** 2, axes=1).T   # (freq, time)


def _norm_db(P, floor=50.0):
    d = 10 * np.log10(P + 1e-12)
    d = np.clip(d - d.max(), -floor, 0)
    return (d / floor + 1).astype(np.float32)


def images(x, v_est: float, cfg: RadarConfig = DEFAULT):
    """Two-scale micro-Doppler image (2, 64, 64):
    ch0 wide band  (+/-143 m/s, 4.5 m/s per bin) -> rotor blade flashes
    ch1 zoom band  (+/-9 m/s around the body, 0.28 m/s per bin) -> limbs/wings/wheels
    """
    Pw = _stft_power(x, 256, 256)[:, :IMG]                   # (256, 64)
    Pw = Pw.reshape(IMG, 4, IMG).sum(1)
    t = np.arange(x.size) * cfg.md_pri
    xc = x * np.exp(-1j * 2 * np.pi * (2 * v_est / cfg.wavelength) * t)
    xz = signal.decimate(signal.decimate(xc, 4, ftype="fir"), 4, ftype="fir")
    Pz = _stft_power(xz, 64, 16)[:, :IMG]                    # (64, 64)
    return np.stack([_norm_db(Pw), _norm_db(Pz)])


def zoom_axis(cfg: RadarConfig = DEFAULT):
    fs = cfg.md_prf / ZOOM_DECIM
    return (np.arange(IMG) - IMG // 2) * fs / IMG * cfg.wavelength / 2


def wide_axis(cfg: RadarConfig = DEFAULT):
    return (np.arange(IMG) - IMG // 2) * cfg.md_prf / IMG * cfg.wavelength / 2


# ----------------------------------------------------- hand-crafted features
FEATURES = ["speed", "wide_offbody_frac", "wide_flash_var", "wide_extent", "zoom_extent",
            "zoom_offbody_frac", "zoom_mod_freq", "zoom_mod_strength", "zoom_entropy",
            "wide_entropy", "zoom_centroid_std"]


def features(img, speed: float, cfg: RadarConfig = DEFAULT) -> np.ndarray:
    Pw = 10 ** ((img[0] - 1) * 5)
    Pz = 10 ** ((img[1] - 1) * 5)

    def extent(P, db):
        s = P.mean(1)
        return float(np.sum(s > s.max() * 10 ** (-db / 10)))

    def entropy(P):
        s = P.mean(1)
        p = s / s.sum()
        return float(-(p * np.log(p + 1e-12)).sum())

    cw = int(np.argmax(Pw.mean(1)))
    offw = np.ones(IMG, bool)
    offw[max(cw - 2, 0):cw + 3] = False
    ew = Pw[offw].sum(0)
    wide_frac = float(ew.sum() / Pw.sum())
    flash_var = float(np.std(ew) / (np.mean(ew) + 1e-12))
    cz = IMG // 2
    offz = np.ones(IMG, bool)
    offz[cz - 1:cz + 2] = False
    ez = Pz[offz].sum(0)
    z_frac = float(ez.sum() / Pz.sum())
    env = ez - ez.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(env.size))) ** 2
    fs_frames = cfg.md_prf / ZOOM_DECIM / 16
    fz = np.fft.rfftfreq(env.size, 1 / fs_frames)
    j = 1 + int(np.argmax(spec[1:]))
    mod_f = float(fz[j])
    mod_s = float(spec[j] / (spec[1:].mean() + 1e-12))
    vel = np.arange(IMG)[:, None]
    cent = (Pz * vel).sum(0) / (Pz.sum(0) + 1e-12)
    return np.array([abs(speed), wide_frac, flash_var, extent(Pw, 30), extent(Pz, 20), z_frac,
                     mod_f, mod_s, entropy(Pz), entropy(Pw), float(np.std(cent))], np.float32)
