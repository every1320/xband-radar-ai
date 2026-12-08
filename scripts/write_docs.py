"""Generate README.md and docs/benefits_limits.md from results/*.json (numbers stay in sync).

Usage:  python scripts/write_docs.py
"""
from __future__ import annotations

import json

from common import RESULTS, ROOT

from radar_ai.config import DEFAULT as CFG


def main():
    det = json.loads((RESULTS / "detection.json").read_text())
    doa = json.loads((RESULTS / "doa.json").read_text())
    cls = json.loads((RESULTS / "classification.json").read_text())

    snr = det["clutter"]["snr_db"]
    pdc = det["clutter"]["pd"]

    def snr_at(c, lv):
        return next(s for s, p in zip(snr, c) if p >= lv)

    s_c, s_o = snr_at(pdc["CNN"], 0.6), snr_at(pdc["OS-CFAR"], 0.6)
    i8 = snr.index(8)
    seps = doa["seps"]
    j2, j15 = seps.index(2.0), seps.index(1.5)
    k20 = doa["snr_db"].index(20)
    r1, r2, s2 = doa["S1"]["res10"], doa["S2"]["res10"], doa["S2"]["rmse"]
    tim = doa["timing_ms_per_snapshot"]
    spd = tim["DML (cal. table)"] / tim["DL (NumPy, batch)"]
    acc = cls["acc"]
    sw, de, o = cls["snr_sweep"], cls["data_eff"], cls["ood"]
    kinds = det["clutter"]["pd_by_kind"]["CNN"]
    drift = det["pfa_drift_noise_to_clutter"]
    dcls = (acc["CNN (images)"] - acc["RF (features)"]) * 100
    ood = ", ".join(f"{k} {v * 100:.0f} %" for k, v in o["predicted_as"].items() if v > 0.01)

    bl = f"""### Where AI helped

| Situation | Classical method struggles because... | Measured effect of AI |
|---|---|---|
| Detection in clutter (weather edges, residual ground clutter, close targets) | CFAR assumes locally homogeneous noise; it must raise the threshold to hold Pfa | **+{s_o - s_c} dB** SNR gain at Pd = 0.6 (Pfa = 1e-4); at {snr[i8]} dB Pd {pdc['CNN'][i8] * 100:.0f} % vs {pdc['OS-CFAR'][i8] * 100:.0f} % (OS-CFAR) |
| DOA on real hardware (coupling, radome distortion) | MUSIC/FFT need an exact array model; one-point calibration leaves angle-dependent errors | RMSE {s2['DL (unit)'][k20]:.3f}° vs {s2['MUSIC (cal.)'][k20]:.2f}° (MUSIC, cal.) at 20 dB; two targets 2° apart resolved {r2['DL (unit)'][j2] * 100:.0f} % vs {r2['MUSIC (cal.)'][j2] * 100:.0f} % |
| Replacing an expensive optimal estimator | Deterministic ML needs an iterative multi-dimensional search | ML-level accuracy at **{spd:.0f}x** less compute ({tim['DL (NumPy, batch)'] * 1e3:.0f} µs vs {tim['DML (cal. table)']:.1f} ms) |
| Micro-Doppler patterns | Hand-made features lose information at low SNR | {acc['CNN (images)'] * 100:.1f} % vs {acc['RF (features)'] * 100:.1f} % accuracy ({dcls:+.1f} pt); at {sw['snr_db'][1]} dB {sw['CNN (images)'][1] * 100:.0f} % vs {sw['RF (features)'][1] * 100:.0f} % |

### Where it did not help, or created new risks

- **No gain when the textbook model holds** - white-noise detection (all detectors equal) and single-target DOA on an ideal array (FFT is already on the Cramér-Rao bound).
- **Optimal methods still win at the extreme** - deterministic ML resolves 1.5° separations better ({r1['DML'][j15] * 100:.0f} % vs {r1['DL'][j15] * 100:.0f} %).
- **No CFAR guarantee** - the CNN's threshold is empirical. In this test it was more robust than CFAR ({drift['CNN'] / det['pfa']:.0f}x vs {drift['CA-CFAR'] / det['pfa']:.0f}x Pfa increase when moved from noise to clutter), but that holds only for clutter like the training data.
- **Hard targets stay hard** - in clutter the CNN still detects only {kinds['patch'][0] * 100:.0f} % of targets inside weather and {kinds['slow'][0] * 100:.0f} % of slow walkers (SNR 4-10 dB).
- **Changes outside the training set** - an Rx failure degrades the DOA network at low SNR until it is re-trained; with three sources 4° apart it resolves {doa['S4']['res']['DL'][0] * 100:.0f} % vs 100 % for MUSIC.
- **Confident errors on unseen classes** - a fixed-wing drone (not in training) is labelled {ood}, with {o['mean_max_softmax_ood'] * 100:.0f} % mean confidence; a 95 % confidence gate flags only {o['ood_flagged_frac'] * 100:.0f} %.
- **Data hunger** - with {de['n_per_class'][0]} samples per class: CNN {de['CNN (images)'][0] * 100:.0f} % vs features {de['RF (features)'][0] * 100:.0f} %.
- **Simulation-to-reality gap** - all data are simulated. Real clutter, multipath, interference and measured micro-Doppler will differ; measured-data validation is required before any claim about field performance.

### What a production design would add
Measured calibration/clutter/target data for fine-tuning and validation; hybrid structures (CFAR fallback, DL initialisation + short ML refinement, open-set rejection); online Pfa and drift monitoring; quantised models on the radar's FPGA/SoC/NPU.
"""
    (ROOT / "docs" / "benefits_limits.md").write_text(bl)

    readme = f"""# X-band Radar AI

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://xband-radar-ai.streamlit.app)

**Live demo:** <https://xband-radar-ai.streamlit.app>. Build a scene (drones, birds, people, vehicles, clutter), run one radar frame through the whole chain, and compare CFAR vs CNN detections, FFT/MUSIC/ML vs DL angles and feature vs CNN classification side by side. No install needed. A sleeping app takes about 30 s to wake up.

**Full write-up:** [X-band Radar AI technical report (PDF, 10 pages)](docs/xband_radar_ai_report.pdf) · [Deployment guide](DEPLOY.md)

**Where deep learning helps an FMCW MIMO radar - and where it does not.**

An X-band (9.5 GHz) FMCW TDM-MIMO surveillance radar ({CFG.n_tx} Tx x {CFG.n_rx} Rx = {CFG.n_virt}-element virtual array) is simulated from raw ADC samples to target class. At three stages a neural network is compared with the strongest classical method on **identical data and identical operating points**.

![pipeline](results/figures/pipeline.png)

| Stage | Classical baseline | AI method | Result |
|---|---|---|---|
| Detection | CA-CFAR, OS-CFAR (after clutter removal) | Dilated fully-convolutional CNN ({det['n_params'] / 1e3:.1f} k params) | **+{s_o - s_c} dB** in clutter at Pd 0.6 / Pfa 1e-4; no gain in pure noise |
| Direction of arrival (1 snapshot) | FFT, FBSS-MUSIC, deterministic ML with calibration table | MLP on phase-invariant snapshot features | ML-level accuracy at **{spd:.0f}x** less compute; on a real unit, 2° pair resolved {r2['DL (unit)'][j2] * 100:.0f} % vs {r2['MUSIC (cal.)'][j2] * 100:.0f} % (MUSIC) |
| Micro-Doppler classification | 11 features + Random Forest | 2-scale micro-Doppler CNN | **{acc['CNN (images)'] * 100:.1f} %** vs {acc["RF (features)"] * 100:.1f} %; misclassifies an unseen class |

> All results come from simulated data. They show relative behaviour under controlled conditions, not field performance.

## Radar
| | |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in CFG.summary().items()) + f"""

## Results
### 1. Detection - CFAR vs CNN
![pd](results/figures/det_pd_vs_snr.png)
![example](results/figures/det_example.png)

### 2. Direction of arrival - FFT / MUSIC / ML vs DL
Scenarios: ideal array, a real unit (gain/phase errors, coupling, radome distortion), and an Rx failure in the field.
![doa](results/figures/doa_overview.png)

### 3. Micro-Doppler classification - features + RF vs CNN
![examples](results/figures/cls_examples.png)
![confusion](results/figures/cls_confusion.png)
![snr](results/figures/cls_snr_data.png)

## Benefits and limits
{bl}
## Quick start
```bash
pip install -r requirements.txt          # dashboard (NumPy inference, no PyTorch)
streamlit run app.py

pip install -r requirements-train.txt    # + PyTorch / matplotlib / pytest
python scripts/train_detection.py        # ~15 min on 2 CPU cores
python scripts/train_doa.py              # ~25 min
python scripts/train_classifier.py       # ~10 min
python scripts/make_figures.py
python scripts/write_docs.py             # README + docs from results/*.json
python scripts/build_report.py           # docs/xband_radar_ai_report.pdf
python -m pytest -q
```
Each training script has a `--quick` flag for a smoke test (1-3 min).

## Repository layout
```
radar_ai/        config, FMCW simulator, array model, classical DSP (CFAR, MUSIC, ML, CRB),
                 detection / DOA / micro-Doppler modules, NumPy inference, end-to-end pipeline
scripts/         training + evaluation, figures, docs and PDF report
models/          trained weights (.npz, used by the app)
results/         metrics (JSON) and figures
docs/            technical report (PDF), benefits & limits
tests/           simulator sanity checks, NumPy-vs-PyTorch parity
app.py           Streamlit dashboard
```

## License
MIT
"""
    (ROOT / "README.md").write_text(readme)
    print("README.md and docs/benefits_limits.md written")


if __name__ == "__main__":
    main()
