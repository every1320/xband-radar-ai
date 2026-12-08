"""Radar system parameters for the X-band FMCW TDM-MIMO surveillance radar.

All derived quantities are computed from a small set of primary parameters so
that the simulator, the signal processing chain and the dashboard always agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C0 = 299_792_458.0  # speed of light [m/s]


@dataclass(frozen=True)
class RadarConfig:
    # --- RF / waveform (surveillance mode, TDM-MIMO) -------------------------
    fc: float = 9.5e9            # carrier [Hz] (X-band radiolocation, 8.5-10.5 GHz)
    bandwidth: float = 150e6     # swept bandwidth inside the ADC window [Hz]
    fs: float = 10e6             # complex (IQ) ADC sample rate [Hz]
    n_samples: int = 512         # fast-time samples per chirp
    t_chirp: float = 60e-6       # chirp repetition interval incl. idle [s]
    n_tx: int = 4                # TDM transmitters
    n_rx: int = 8                # receivers
    n_loops: int = 64            # chirp loops per frame (slow-time samples)

    # --- Track-dwell mode for classification (single Tx, high PRF) ----------
    md_pri: float = 55e-6        # pulse repetition interval [s]
    md_dwell: float = 1.0        # dwell time [s]

    # ---------------------------------------------------------------- derived
    @property
    def wavelength(self) -> float:
        return C0 / self.fc

    @property
    def t_adc(self) -> float:
        return self.n_samples / self.fs

    @property
    def slope(self) -> float:
        return self.bandwidth / self.t_adc

    @property
    def range_res(self) -> float:
        return C0 / (2.0 * self.bandwidth)

    @property
    def r_max(self) -> float:
        # complex sampling -> full fs is usable beat bandwidth
        return self.fs * C0 / (2.0 * self.slope)

    @property
    def t_loop(self) -> float:
        return self.n_tx * self.t_chirp

    @property
    def v_max(self) -> float:
        return self.wavelength / (4.0 * self.t_loop)

    @property
    def v_res(self) -> float:
        return self.wavelength / (2.0 * self.n_loops * self.t_loop)

    @property
    def n_virt(self) -> int:
        return self.n_tx * self.n_rx

    @property
    def virt_pos(self) -> np.ndarray:
        """Virtual element positions in units of lambda/2.

        Rx spacing = lambda/2, Tx spacing = n_rx * lambda/2 -> filled ULA.
        Virtual channel index v = tx * n_rx + rx.
        """
        tx = np.repeat(np.arange(self.n_tx), self.n_rx)
        rx = np.tile(np.arange(self.n_rx), self.n_tx)
        return (tx * self.n_rx + rx).astype(float)

    @property
    def virt_tx(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_tx), self.n_rx)

    @property
    def angle_res_deg(self) -> float:
        """Rayleigh resolution at boresight, 2/N rad."""
        return float(np.degrees(2.0 / self.n_virt))

    @property
    def md_prf(self) -> float:
        return 1.0 / self.md_pri

    @property
    def md_v_unamb(self) -> float:
        return self.wavelength * self.md_prf / 4.0

    @property
    def md_n_pulses(self) -> int:
        return int(round(self.md_dwell / self.md_pri))

    # ------------------------------------------------------------- utilities
    def range_axis(self) -> np.ndarray:
        return np.arange(self.n_samples) * self.range_res

    def velocity_axis(self) -> np.ndarray:
        return (np.arange(self.n_loops) - self.n_loops // 2) * self.v_res

    def summary(self) -> dict:
        return {
            "Carrier frequency": f"{self.fc / 1e9:.2f} GHz",
            "Wavelength": f"{self.wavelength * 1e3:.1f} mm",
            "Sweep bandwidth": f"{self.bandwidth / 1e6:.0f} MHz",
            "Range resolution": f"{self.range_res:.2f} m",
            "Instrumented range": f"{self.r_max:.0f} m",
            "MIMO": f"{self.n_tx} Tx x {self.n_rx} Rx (TDM) -> {self.n_virt}-element virtual ULA",
            "Angular resolution (boresight)": f"{self.angle_res_deg:.1f} deg",
            "Chirp interval / loop": f"{self.t_chirp * 1e6:.0f} us / {self.t_loop * 1e6:.0f} us",
            "Unambiguous velocity": f"+/-{self.v_max:.1f} m/s",
            "Velocity resolution": f"{self.v_res:.2f} m/s",
            "Frame (CPI)": f"{self.n_loops * self.t_loop * 1e3:.2f} ms",
            "Track-dwell PRF / dwell": f"{self.md_prf / 1e3:.1f} kHz / {self.md_dwell:.1f} s",
            "Track-dwell unambiguous velocity": f"+/-{self.md_v_unamb:.0f} m/s",
        }


DEFAULT = RadarConfig()
