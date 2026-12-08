"""Virtual-array model with realistic hardware impairments.

A TDM-MIMO virtual channel is the product of one Tx path and one Rx path, so
gain/phase errors are modelled per physical Tx and Rx and multiplied together.
Mutual coupling is modelled between neighbouring Rx elements (banded Toeplitz),
and a failed Rx element removes four virtual channels (one per Tx).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DEFAULT, RadarConfig


@dataclass
class ArrayModel:
    cfg: RadarConfig = DEFAULT
    tx_err: np.ndarray | None = None      # complex (n_tx,)
    rx_err: np.ndarray | None = None      # complex (n_rx,)
    rx_coupling: np.ndarray | None = None  # complex (n_rx, n_rx)
    failed_rx: tuple = field(default_factory=tuple)
    # angle-dependent element-pattern / radome distortion: complex log-gain
    # coefficients (n_virt, P) applied as exp(sum_p c_p * sin(theta)^(p+1))
    pattern: np.ndarray | None = None

    def __post_init__(self):
        c = self.cfg
        if self.tx_err is None:
            self.tx_err = np.ones(c.n_tx, complex)
        if self.rx_err is None:
            self.rx_err = np.ones(c.n_rx, complex)
        if self.rx_coupling is None:
            self.rx_coupling = np.eye(c.n_rx, dtype=complex)
        self._build()

    def _build(self):
        c = self.cfg
        g = np.kron(self.tx_err, self.rx_err)                      # (n_virt,)
        cm = np.kron(np.eye(c.n_tx), self.rx_coupling)             # block diagonal
        mask = np.ones(c.n_virt)
        for r in self.failed_rx:
            mask[np.arange(c.n_tx) * c.n_rx + r] = 0.0
        # effective linear operator applied to ideal steering vectors
        self.M = (mask[:, None] * cm) * g[None, :]
        self.mask = mask
        self.is_ideal = (np.allclose(self.M, np.eye(c.n_virt)) and self.pattern is None)

    # ------------------------------------------------------------------ API
    @property
    def n(self) -> int:
        return self.cfg.n_virt

    def ideal_steering(self, theta_deg) -> np.ndarray:
        """(n_virt, len(theta)) ideal steering matrix."""
        th = np.radians(np.atleast_1d(theta_deg))
        return np.exp(1j * np.pi * np.outer(self.cfg.virt_pos, np.sin(th)))

    def steering(self, theta_deg) -> np.ndarray:
        """True (impaired) steering matrix of this unit."""
        a = self.ideal_steering(theta_deg)
        if self.pattern is not None:
            u = np.sin(np.radians(np.atleast_1d(theta_deg)))
            powers = np.stack([u ** (p + 1) for p in range(self.pattern.shape[1])])  # (P, T)
            a = a * np.exp(self.pattern @ powers)
        return self.M @ a

    def with_failed_rx(self, rx: tuple) -> "ArrayModel":
        return ArrayModel(self.cfg, self.tx_err.copy(), self.rx_err.copy(),
                          self.rx_coupling.copy(), tuple(rx),
                          None if self.pattern is None else self.pattern.copy())

    def describe(self) -> dict:
        g = np.kron(self.tx_err, self.rx_err)
        return {
            "gain_err_rms_db": float(np.std(20 * np.log10(np.abs(g)))),
            "phase_err_rms_deg": float(np.degrees(np.std(np.angle(g)))),
            "coupling_adjacent_db": float(20 * np.log10(abs(self.rx_coupling[0, 1]) + 1e-12)),
            "failed_rx": list(self.failed_rx),
            "pattern_phase_rms_deg": self.pattern_phase_rms(),
        }

    def pattern_phase_rms(self) -> float:
        """RMS (over elements and +/-60 deg) of the angle-dependent phase distortion
        that remains after an ideal boresight calibration."""
        if self.pattern is None:
            return 0.0
        th = np.linspace(-60, 60, 121)
        u = np.sin(np.radians(th))
        powers = np.stack([u ** (p + 1) for p in range(self.pattern.shape[1])])
        ph = np.degrees(np.imag(self.pattern @ powers))
        return float(np.sqrt(np.mean(ph ** 2)))


def random_unit(cfg: RadarConfig = DEFAULT, seed: int = 7, gain_db: float = 0.7,
                phase_deg: float = 12.0, coupling_db: float = -18.0,
                pattern_deg: float = 6.0, pattern_db: float = 0.4,
                failed_rx: tuple = ()) -> ArrayModel:
    """A specific, fixed hardware unit with gain/phase errors and coupling."""
    rng = np.random.default_rng(seed)

    def err(n):
        return (10 ** (rng.normal(0, gain_db, n) / 20)
                * np.exp(1j * np.radians(rng.normal(0, phase_deg, n))))

    tx, rx = err(cfg.n_tx), err(cfg.n_rx)
    c1 = 10 ** (coupling_db / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    c2 = 10 ** ((coupling_db - 10) / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    cm = np.eye(cfg.n_rx, dtype=complex)
    for i in range(cfg.n_rx - 1):
        cm[i, i + 1] = cm[i + 1, i] = c1
    for i in range(cfg.n_rx - 2):
        cm[i, i + 2] = cm[i + 2, i] = c2
    # radome / element-pattern distortion, per physical Tx and Rx element,
    # smooth in sin(theta) (3rd order), combined multiplicatively per virtual channel
    P = 3
    def pat(n):
        ph = np.radians(rng.normal(0, pattern_deg, (n, P))) / np.array([0.55, 0.45, 0.4])
        lg = rng.normal(0, pattern_db, (n, P)) * np.log(10) / 20
        return lg + 1j * ph
    pt, pr = pat(cfg.n_tx), pat(cfg.n_rx)
    pattern = (pt[:, None, :] + pr[None, :, :]).reshape(cfg.n_virt, P)
    return ArrayModel(cfg, tx, rx, cm, tuple(failed_rx), pattern)
