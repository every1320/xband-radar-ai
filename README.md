# X-band Radar AI

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://xband-radar-ai.streamlit.app) [![tests](https://github.com/every1320/xband-radar-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/every1320/xband-radar-ai/actions/workflows/tests.yml)

**Live demo:** <https://xband-radar-ai.streamlit.app>. Build a scene (drones, birds, people, vehicles, clutter), run one radar frame through the whole chain, and compare CFAR vs CNN detections, FFT/MUSIC/ML vs DL angles and feature vs CNN classification side by side. No install needed. A sleeping app takes about 30 s to wake up.

**Full write-up:** [X-band Radar AI technical report (PDF, 10 pages)](docs/xband_radar_ai_report.pdf) · [Deployment guide](DEPLOY.md)

**Where deep learning helps an FMCW MIMO radar - and where it does not.**

An X-band (9.5 GHz) FMCW TDM-MIMO surveillance radar (4 Tx x 8 Rx = 32-element virtual array) is simulated from raw ADC samples to target class. At three stages a neural network is compared with the strongest classical method on **identical data and identical operating points**.

![pipeline](results/figures/pipeline.png)

| Stage | Classical baseline | AI method | Result |
|---|---|---|---|
| Detection | CA-CFAR, OS-CFAR (after clutter removal) | Dilated fully-convolutional CNN (9.4 k params) | **+8 dB** in clutter at Pd 0.6 / Pfa 1e-4; no gain in pure noise |
| Direction of arrival (1 snapshot) | FFT, FBSS-MUSIC, deterministic ML with calibration table | MLP on phase-invariant snapshot features | ML-level accuracy, **1.6x** faster in batch and **5x** one at a time; on a real unit, 2° pair resolved 93 % vs 88 % (ML, same calibration table) and 56 % (MUSIC, one-point calibration) |
| Micro-Doppler classification | 11 features + Random Forest | 2-scale micro-Doppler CNN | **98.9 %** vs 93.6 %; misclassifies an unseen class |

> All results come from simulated data. They show relative behaviour under controlled conditions, not field performance.

## Radar
| | |
|---|---|
| Carrier frequency | 9.50 GHz |
| Wavelength | 31.6 mm |
| Sweep bandwidth | 150 MHz |
| Range resolution | 1.00 m |
| Instrumented range | 512 m |
| MIMO | 4 Tx x 8 Rx (TDM) -> 32-element virtual ULA |
| Angular resolution (boresight) | 3.6 deg |
| Chirp interval / loop | 60 us / 240 us |
| Unambiguous velocity | +/-32.9 m/s |
| Velocity resolution | 1.03 m/s |
| Frame (CPI) | 15.36 ms |
| Track-dwell PRF / dwell | 18.2 kHz / 1.0 s |
| Track-dwell unambiguous velocity | +/-143 m/s |

## Results
### 1. Detection - CFAR vs CNN
![pd](results/figures/det_pd_vs_snr.png)
![example](results/figures/det_example.png)

The curves above use one threshold per detector for the whole map. With one threshold per Doppler bin the CFARs recover part of the gap:

![per-Doppler threshold](results/figures/det_pd_doppler_threshold.png)

### 2. Direction of arrival - FFT / MUSIC / ML vs DL
Scenarios: ideal array, a real unit (gain/phase errors, coupling, radome distortion), and an Rx failure in the field.
![doa](results/figures/doa_overview.png)

### 3. Micro-Doppler classification - features + RF vs CNN
![examples](results/figures/cls_examples.png)
![confusion](results/figures/cls_confusion.png)
![snr](results/figures/cls_snr_data.png)

## Benefits and limits
### Where AI helped

| Situation | Classical method struggles because... | Measured effect of AI |
|---|---|---|
| Detection in clutter (weather edges, residual ground clutter, close targets) | CFAR assumes locally homogeneous noise; it must raise the threshold to hold Pfa | **+8 dB** SNR gain at Pd = 0.6 (Pfa = 1e-4); at 8 dB Pd 67 % vs 0 % (OS-CFAR, one threshold for the whole map) or 39 % (OS-CFAR, one threshold per Doppler bin) |
| DOA on real hardware (coupling, radome distortion) | MUSIC/FFT need an exact array model; one-point calibration leaves angle-dependent errors | RMSE 0.034° vs 0.15° (MUSIC, cal.) at 20 dB; two targets 2° apart resolved 92 % vs 56 %. Most of this comes from the calibration data: ML with the same calibration table reaches 0.031° and 88 % |
| Replacing an expensive optimal estimator | Deterministic ML needs an iterative multi-dimensional search | Similar accuracy, and **1.6x** faster when both are vectorised (67 vs 106 µs per snapshot), **5x** faster one snapshot at a time (0.7 vs 3.7 ms) |
| Micro-Doppler patterns | Hand-made features lose information at low SNR | 98.9 % vs 93.6 % accuracy (+5.3 pt); at -10 dB 95 % vs 84 % |

### Where it did not help, or created new risks

- **No gain when the textbook model holds** - white-noise detection (all detectors equal) and single-target DOA on an ideal array (FFT is already on the Cramér-Rao bound).
- **Optimal methods still win at the extreme** - deterministic ML resolves 1.5° separations better (77 % vs 66 % on the ideal array, 73 % vs 65 % on the real unit).
- **A poorly set CFAR looks worse than CFAR is** - with one threshold for the whole map, residual clutter in a few Doppler bins blinds the CFARs everywhere below 10 dB. One threshold per Doppler bin recovers more than half of the gap (OS-CFAR at 8 dB: 0 % -> 39 %). The CNN stays ahead (68 %; still 8 dB at Pd 0.6).
- **No CFAR guarantee** - the CNN's threshold is empirical. In this test it was more robust than CFAR (12x vs 105x Pfa increase when moved from noise to clutter), but that holds only for clutter like the training data.
- **Hard targets stay hard** - in clutter the CNN still detects only 19 % of targets inside weather and 62 % of slow walkers (SNR 4-10 dB).
- **Changes outside the training set** - an Rx failure degrades the DOA network at low SNR until it is re-trained; with three sources 4° apart it resolves 70 % vs 100 % for MUSIC.
- **Confident errors on unseen classes** - a fixed-wing drone (not in training) is labelled drone 62 %, vehicle 38 %, with 80 % mean confidence; a 95 % confidence gate flags only 39 %.
- **Data hunger** - with 100 samples per class: CNN 80 % vs features 89 %.
- **Simulation-to-reality gap** - all data are simulated. Real clutter, multipath, interference and measured micro-Doppler will differ; measured-data validation is required before any claim about field performance.

### What a production design would add
Measured calibration/clutter/target data for fine-tuning and validation; hybrid structures (CFAR fallback, DL initialisation + short ML refinement, open-set rejection); online Pfa and drift monitoring; quantised models on the radar's FPGA/SoC/NPU.

## Quick start
```bash
pip install -r requirements.txt          # dashboard (NumPy inference, no PyTorch)
streamlit run app.py

pip install -r requirements-train.txt    # + PyTorch / matplotlib / pytest
python scripts/train_detection.py        # ~15 min on 2 CPU cores
python scripts/train_doa.py              # ~25 min
python scripts/train_classifier.py       # ~10 min
python scripts/check_baselines.py        # ~5 min, stronger settings for the classical methods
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

## How AI was used

The code and most of the text were written with an AI coding assistant (Claude). My part was:

- choosing the topic and setting the requirements and specifications
- setting the radar conditions from my hands-on RF experience
- reviewing the results and deciding what to change
- running and testing the program and the dashboard

## License
MIT
