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
