"""Sanity and parity tests.  Run:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar_ai import doa as A  # noqa: E402
from radar_ai import dsp, microdoppler as M  # noqa: E402
from radar_ai.array import ArrayModel  # noqa: E402
from radar_ai.config import DEFAULT as C  # noqa: E402
from radar_ai.nn_numpy import ClassifierNP, DetectorNP, DoaNP, MODEL_DIR  # noqa: E402
from radar_ai.sim import FMCWSimulator, PointTarget  # noqa: E402


def test_derived_parameters():
    assert abs(C.range_res - 1.0) < 0.01
    assert abs(C.r_max - 512) < 1
    assert abs(C.v_max - 32.9) < 0.1
    assert C.n_virt == 32 and np.allclose(C.virt_pos, np.arange(32))


def test_point_target_range_velocity_angle_snr():
    sim = FMCWSimulator()
    rng = np.random.default_rng(0)
    t = PointTarget(100 * C.range_res, 4 * C.v_res, 12.0, 20.0)
    cube = sim.frame([t], None, rng, noise=False)
    rd = dsp.range_doppler(cube)
    P = dsp.nci(rd)
    d, r = np.unravel_index(np.argmax(P), P.shape)
    db, rb = sim.target_cell(t)
    assert (d, r) == (round(db), round(rb))
    assert abs(10 * np.log10(P[d, r]) - 20.0) < 0.2           # on-bin SNR definition
    snap = dsp.tdm_compensate(rd[:, d, r], d)
    az = dsp.pick_peaks(dsp.bartlett_spectrum(snap, C.virt_pos), dsp.ANG_GRID_FINE, 1)[0]
    assert abs(az - 12.0) < 0.05


def test_noise_floor_unit():
    sim = FMCWSimulator()
    P = dsp.nci(dsp.range_doppler(sim.noise(np.random.default_rng(1))))
    assert abs(P.mean() - 1.0) < 0.02


def test_crb_matches_fft_at_high_snr():
    rng = np.random.default_rng(3)
    arr = ArrayModel()
    ang = A.draw_angles(rng, 300, 1, ang_lim=30)
    Y = A.make_snapshots(rng, arr, ang, 20.0)
    est = np.array([A.est_fft(y, 1, C.virt_pos)[0] for y in Y])
    rmse = np.sqrt(np.mean((est - ang[:, 0]) ** 2))
    crb = np.sqrt(np.mean(dsp.crb_single_deg(20.0, 32, ang[:, 0]) ** 2))
    assert rmse < 1.3 * crb


@pytest.mark.skipif(not (MODEL_DIR / "detector.pt").exists(), reason="no torch weights")
def test_numpy_torch_parity():
    torch = pytest.importorskip("torch")
    from radar_ai.models_torch import ClsNet, DetNet, DoaNet
    rng = np.random.default_rng(0)
    net = DetNet()
    net.load_state_dict(torch.load(MODEL_DIR / "detector.pt"))
    P = rng.exponential(1.0, (64, 96)).astype(np.float32)
    with torch.no_grad():
        ref = torch.sigmoid(net(torch.tensor(DetectorNP.preprocess(P))[None, None]))[0].numpy()
    assert np.abs(DetectorNP().score(P) - ref).max() < 1e-4
    for name in ("doa_ideal", "doa_unit"):
        net = DoaNet()
        net.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt"))
        Y = rng.standard_normal((4, 32)) + 1j * rng.standard_normal((4, 32))
        with torch.no_grad():
            ref = torch.sigmoid(net(torch.tensor(A.features(Y)))).numpy()
        assert np.abs(DoaNP(MODEL_DIR / f"{name}.npz").spectrum(Y) - ref).max() < 1e-4
    net = ClsNet()
    net.load_state_dict(torch.load(MODEL_DIR / "classifier.pt"))
    net.eval()
    img = rng.random((2, 64, 64)).astype(np.float32)
    with torch.no_grad():
        ref = torch.softmax(net(torch.tensor(img)[None], torch.tensor([5.0 / 30.0])), 1)[0].numpy()
    assert np.abs(ClassifierNP().proba(img, 5.0) - ref).max() < 1e-4


def test_microdoppler_shapes():
    rng = np.random.default_rng(0)
    for c in M.CLASSES:
        x, meta = M.signature(c, rng, 5.0)
        img = M.images(x, meta["v"])
        assert img.shape == (2, 64, 64) and 0 <= img.min() and img.max() <= 1
        assert M.features(img, meta["v"]).shape == (len(M.FEATURES),)
