"""Build docs/xband_radar_ai_report.pdf from results/*.json and results/figures/*.png.

Usage:  python scripts/build_report.py
"""
from __future__ import annotations

import json
from datetime import date

from common import FIGS, RESULTS, ROOT

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

from radar_ai.config import DEFAULT as CFG

# ------------------------------------------------------------------ styling
FD = "/usr/share/fonts/truetype/liberation/"
pdfmetrics.registerFont(TTFont("Sans", FD + "LiberationSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Sans-B", FD + "LiberationSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-I", FD + "LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Sans-BI", FD + "LiberationSans-BoldItalic.ttf"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")

NAVY = colors.HexColor("#1B2A41")
BLUE = colors.HexColor("#2E86C1")
ORANGE = colors.HexColor("#E67E22")
LIGHT = colors.HexColor("#F4F6F7")
LINE = colors.HexColor("#D5DBDB")
MUTED = colors.HexColor("#5D6D7E")
GREEN = colors.HexColor("#1E8449")
RED = colors.HexColor("#B03A2E")

PAGE_W, PAGE_H = A4
M_L = M_R = 18 * mm
M_T, M_B = 20 * mm, 18 * mm
W = PAGE_W - M_L - M_R

ss = {
    "body": ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=13.4, spaceAfter=5, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="Sans", fontSize=8.2, leading=11, textColor=MUTED),
    "cap": ParagraphStyle("cap", fontName="Sans-I", fontSize=8.2, leading=10.5, textColor=MUTED, spaceBefore=2,
                          spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName="Sans-B", fontSize=16, leading=20, textColor=NAVY, spaceBefore=4,
                         spaceAfter=8),
    "kicker": ParagraphStyle("kicker", fontName="Sans-B", fontSize=8.2, leading=10, textColor=ORANGE,
                             spaceBefore=10, spaceAfter=1, keepWithNext=1),
    "take": ParagraphStyle("take", fontName="Sans", fontSize=9.6, leading=13.2, textColor=NAVY),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=11.5, leading=15, textColor=NAVY, spaceBefore=8,
                         spaceAfter=4, keepWithNext=1),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9.6, leading=13.2, leftIndent=11, bulletIndent=2,
                             spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.4, leading=10.8),
    "cellb": ParagraphStyle("cellb", fontName="Sans-B", fontSize=8.4, leading=10.8, textColor=colors.white),
    "kpi_v": ParagraphStyle("kv", fontName="Sans-B", fontSize=17, leading=20, textColor=ORANGE),
    "kpi_l": ParagraphStyle("kl", fontName="Sans", fontSize=8, leading=10, textColor=MUTED),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.2, leading=10.6, backColor=LIGHT,
                           borderPadding=(4, 5, 4, 5), spaceBefore=3, spaceAfter=8),
}


def P(t, s="body"):
    return Paragraph(t, ss[s])


def bullets(items):
    return [Paragraph(t, ss["bullet"], bulletText="•") for t in items]


def fig(name, width=W, cap=None, keep=True):
    from PIL import Image as PI
    im = PI.open(FIGS / name)
    h = width * im.size[1] / im.size[0]
    out = [Image(str(FIGS / name), width=width, height=h)]
    if cap:
        out.append(P(cap, "cap"))
    return KeepTogether(out) if keep else out


def table(rows, widths, header=True, zebra=True, align_right_from=None):
    data = [[c if not isinstance(c, str) else Paragraph(c, ss["cellb" if (header and i == 0) else "cell"])
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2), ("LEFTPADDING", (0, 0), (-1, -1), 5),
          ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st))
    return t


def banner(kicker, title, takeaway=None):
    """Section opener: orange kicker, title, and a one-line takeaway box."""
    out = [Paragraph(kicker, ss["kicker"]), Paragraph(title, ss["h1"])]
    if takeaway:
        t = Table([[Paragraph(takeaway, ss["take"])]], colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF5E7")),
                               ("LINEBEFORE", (0, 0), (0, -1), 3, ORANGE),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                               ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        out += [t, Spacer(1, 8)]
    return out


def kpi_row(items):
    cells = [[P(v, "kpi_v"), P(l, "kpi_l")] for v, l in items]
    t = Table([[Table([[c[0]], [c[1]]], colWidths=[W / len(items) - 8]) for c in cells]],
              colWidths=[W / len(items)] * len(items))
    st = [("BOX", (i, 0), (i, 0), 0.6, LINE) for i in range(len(items))]
    st += [("LINEABOVE", (i, 0), (i, 0), 2.2, ORANGE) for i in range(len(items))]
    st += [("BACKGROUND", (0, 0), (-1, -1), colors.white), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]
    t.setStyle(TableStyle(st))
    return t


# ------------------------------------------------------------- page frames
def on_cover(c, doc):
    c.saveState()
    c.setFillColor(NAVY)
    c.rect(0, PAGE_H - 92 * mm, PAGE_W, 92 * mm, fill=1, stroke=0)
    c.setFillColor(ORANGE)
    c.rect(0, PAGE_H - 92 * mm, PAGE_W, 2.2 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Sans", 10)
    c.drawString(M_L, PAGE_H - 22 * mm, "PORTFOLIO PROJECT  ·  RADAR SIGNAL PROCESSING  ·  MACHINE LEARNING")
    c.setFont("Sans-B", 30)
    c.drawString(M_L, PAGE_H - 40 * mm, "X-band Radar AI")
    c.setFont("Sans", 13.5)
    c.drawString(M_L, PAGE_H - 50 * mm, "Where deep learning helps an FMCW MIMO radar - and where it does not")
    c.setFont("Sans", 9.5)
    c.setFillColor(colors.HexColor("#D6DBDF"))
    c.drawString(M_L, PAGE_H - 62 * mm, "Detection (CFAR vs CNN)  ·  Direction of arrival (FFT / MUSIC / ML vs DL)  ·  "
                                        "Micro-Doppler classification (RF vs CNN)")
    c.drawString(M_L, PAGE_H - 70 * mm, f"9.5 GHz  ·  {CFG.n_tx}Tx x {CFG.n_rx}Rx TDM-MIMO ({CFG.n_virt} virtual elements)"
                                        f"  ·  {CFG.range_res:.1f} m / {CFG.v_res:.2f} m/s / {CFG.angle_res_deg:.1f}° resolution")
    c.setFillColor(colors.white)
    c.setFont("Sans-B", 9.5)
    c.drawString(M_L, PAGE_H - 82 * mm, "Jaeyoung (Jack) Kim")
    c.setFont("Sans", 9.5)
    c.drawRightString(PAGE_W - M_R, PAGE_H - 82 * mm, date.today().strftime("%B %Y"))
    c.restoreState()


def on_page(c, doc):
    c.saveState()
    c.setStrokeColor(LINE)
    c.setLineWidth(0.5)
    c.line(M_L, PAGE_H - 12 * mm, PAGE_W - M_R, PAGE_H - 12 * mm)
    c.setFont("Sans", 7.8)
    c.setFillColor(MUTED)
    c.drawString(M_L, PAGE_H - 10 * mm, "X-band Radar AI - technical report")
    c.drawRightString(PAGE_W - M_R, PAGE_H - 10 * mm, "github.com/every1320/xband-radar-ai")
    c.drawRightString(PAGE_W - M_R, 10 * mm, f"{doc.page}")
    c.drawString(M_L, 10 * mm, "All results are from simulated data (see Section 7, Limitations).")
    c.restoreState()


# --------------------------------------------------------------- content
def build():
    det = json.loads((RESULTS / "detection.json").read_text())
    doa = json.loads((RESULTS / "doa.json").read_text())
    cls = json.loads((RESULTS / "classification.json").read_text())
    S = []
    import numpy as np
    from radar_ai.nn_numpy import MODEL_DIR
    z = np.load(MODEL_DIR / "doa_unit.npz")
    n_doa = sum(z[k].size for k in z.files if k[0] in "wb")
    z = np.load(MODEL_DIR / "classifier.npz")
    n_cls = sum(z[k].size for k in z.files if k[:2] in ("cw", "cb", "f1", "f2"))

    snr = det["clutter"]["snr_db"]
    i8 = snr.index(8)
    pdc = det["clutter"]["pd"]
    seps = doa["seps"]
    j2 = seps.index(2.0)
    j15 = seps.index(1.5)
    r10 = doa["S2"]["res10"]
    tim = doa["timing_ms_per_snapshot"]
    chk = json.loads((RESULTS / "baseline_checks.json").read_text())
    cd, tb = chk["detection_clutter"], chk["doa"]["timing_ms_per_snapshot_1_thread"]
    rb = chk["doa"]["resolution_10dB_4000_trials"]
    pdd = cd["pd"]["per_doppler"]
    spd, spd1 = tb["ML, batch"] / tb["DL, batch"], tb["ML, loop"] / tb["DL, one by one"]
    acc = cls["acc"]
    kinds = det["clutter"]["pd_by_kind"]
    drift = det["pfa_drift_noise_to_clutter"]

    def snr_at(curve, level):
        for s, p in zip(snr, curve):
            if p >= level:
                return s
        return None

    s60c, s60o = snr_at(pdc["CNN"], 0.6), snr_at(pdc["OS-CFAR"], 0.6)
    prs = [v / det["pfa"] for env in ("noise", "clutter") for v in det[env]["pfa_realised"].values()]
    pr_lo, pr_hi = min(prs), max(prs)
    gain60 = s60o - s60c

    # ---------------- cover + executive summary
    S.append(Spacer(1, 84 * mm))
    S.append(P("Executive summary", "h1"))
    S.append(P(
        "An X-band FMCW TDM-MIMO surveillance radar was simulated end to end, from raw ADC samples through "
        "detection, direction finding and target classification. At each of three stages a neural network was "
        "compared with the best classical method I could implement fairly, <b>on identical data and identical "
        "operating points</b> (same false-alarm probability, same success criterion). The goal is not to show "
        "that AI wins everywhere, but to measure <b>where it adds value, by how much, and at what cost</b>."))
    S.append(Spacer(1, 4))
    S.append(kpi_row([
        (f"+{gain60} dB", "Detection in clutter: SNR gain of the CNN over OS-CFAR at Pd = 0.6, Pfa = 1e-4"),
        (f"{r10['DL (unit)'][j2] * 100:.0f} %", f"Two targets 2° apart resolved by DL on a real (imperfect) unit "
                                                 f"vs {rb['2.0']['ML (cal. table)'] * 100:.0f} % for ML with the same calibration table and "
                                                 f"{r10['MUSIC (cal.)'][j2] * 100:.0f} % for one-point-calibrated MUSIC"),
        (f"{spd:.1f}-{spd1:.0f}x", "Faster DOA than deterministic ML with similar accuracy "
                                    "(both vectorised / one snapshot at a time)"),
        (f"{acc['CNN (images)'] * 100:.1f} %", f"4-class micro-Doppler accuracy (CNN) vs "
                                               f"{acc['RF (features)'] * 100:.1f} % for features + Random Forest"),
    ]))
    S.append(Spacer(1, 8))
    rows = [["Stage", "Best classical", "AI method", "Verdict"],
            ["Detection", "CA-/OS-CFAR after zero-Doppler clutter removal",
             f"{det['n_params'] / 1e3:.1f} k-parameter dilated CNN on the RD map",
             f"<font color='#1E8449'><b>AI wins in clutter</b></font> (+{gain60} dB at Pd 0.6); "
             f"<b>no gain in pure noise</b> (CFAR already near-optimal)"],
            ["Direction of arrival", "FFT, FBSS-MUSIC, deterministic ML with a measured calibration table",
             "MLP on phase-invariant snapshot features",
             f"<font color='#1E8449'><b>AI ≈ ML accuracy, {spd:.1f}x (batch) to {spd1:.0f}x "
             f"(single) faster</b></font>; beats one-point-calibrated MUSIC; ML still better at 1.5° and below"],
            ["Classification", "11 hand-crafted micro-Doppler features + Random Forest",
             "2-scale micro-Doppler CNN", ""],
            ]
    dcls = (acc["CNN (images)"] - acc["RF (features)"]) * 100
    rows[3][3] = (f"<font color='#1E8449'><b>AI wins</b></font> ({dcls:+.1f} pt)" if dcls > 1 else
                  f"<b>Comparable</b> ({dcls:+.1f} pt)") + f"; <font color='#B03A2E'><b>an unseen class is misclassified</b></font> ({(1 - cls['ood']['ood_flagged_frac']) * 100:.0f} % pass a confidence gate)"
    S.append(table(rows, [26 * mm, 46 * mm, 44 * mm, W - 116 * mm]))
    S.append(Spacer(1, 6))
    S.append(P("<b>Main lesson.</b> AI pays off where the classical method relies on a model that does not hold "
               "(non-Gaussian clutter, imperfect array hardware, hard-to-describe micro-motion) or where the "
               "optimal method is too expensive. It does not pay off where the textbook assumptions hold, and it "
               "brings new risks: no guaranteed false-alarm rate, dependence on the training distribution, and "
               "confident errors on unseen inputs."))
    S.append(PageBreak())

    # ---------------- 1. System
    S.extend(banner("SYSTEM", "1. System and simulator"))
    S.append(P("The radar is a short-range X-band surveillance sensor (counter-drone / perimeter type). "
               "Everything is generated from first principles in Python: the dechirped beat signal of every virtual "
               "channel, chirp and sample, including the Doppler-induced phase ramp between TDM transmitters."))
    sm = CFG.summary()
    keys = list(sm)
    half = (len(keys) + 1) // 2
    prow = [["Parameter", "Value", "Parameter", "Value"]]
    for i in range(half):
        a = keys[i]
        b = keys[i + half] if i + half < len(keys) else ""
        prow.append([a, sm[a], b, sm.get(b, "")])
    S.append(table(prow, [38 * mm, W / 2 - 38 * mm, 42 * mm, W / 2 - 42 * mm]))
    S.append(Spacer(1, 6))
    S.append(fig("pipeline.png", W, "Figure 1 - Processing chain. Orange blocks are the three stages where an AI "
                                    "method is compared with a classical one."))
    S.append(P("Simulation models", "h2"))
    S.extend(bullets([
        "<b>Targets</b>: point scatterers with range, radial velocity, azimuth and per-channel Range-Doppler SNR "
        "(the quantity a detector sees).",
        "<b>Clutter</b>: range-dependent ground clutter (CNR falling as R<super>-3</super>, radar-horizon cut-off) with "
        "K-distributed texture and wind-induced Doppler spread, stationary discretes, and a moving weather/chaff "
        "patch (1-2 m/s spread). Generated in the range-compressed domain so window sidelobes are physical.",
        f"<b>Array hardware</b> (the 'real unit'): Tx/Rx gain-phase errors ({doa['unit']['phase_err_rms_deg']:.0f}° rms), "
        f"Rx mutual coupling ({doa['unit']['coupling_adjacent_db']:.0f} dB adjacent) and an angle-dependent "
        f"radome/element-pattern distortion ({doa['unit']['pattern_phase_rms_deg']:.0f}° rms) that a single "
        "boresight calibration cannot remove; optional failed Rx channel.",
        "<b>Micro-Doppler</b> (track-dwell mode, 18.2 kHz PRF, 1 s): multirotor drones with V.C. Chen's rotating-"
        "blade model, flapping birds (incl. flap-gliding), walking/running humans with gait kinematics, and vehicles "
        "with rotating wheel rims; a fixed-wing drone is kept as an unseen class.",
    ]))
    S.append(P("Validation of the simulator (unit tests): a point target appears in the expected range/Doppler cell "
               "with exactly the specified SNR, the noise floor is 0 dB, TDM phase compensation recovers the true "
               "azimuth to < 0.05°, and the FFT estimator meets the Cramér-Rao bound at high SNR.", "small"))
    S.append(PageBreak())

    # ---------------- 2. Detection
    S.extend(banner("MODULE 1  ·  DETECTION", "2. Detection - CFAR vs CNN",
                    f"<b>Takeaway:</b> +{gain60} dB SNR gain in clutter at the same Pfa (1e-4); no gain in white noise, "
                    "where CFAR is already near-optimal."))
    S.append(P(
        "After zero-Doppler clutter removal, the 32 virtual channels are integrated non-coherently into one "
        f"{CFG.n_loops} x {CFG.n_samples} Range-Doppler map. Baselines are 2-D cell-averaging CFAR and 2-D "
        "ordered-statistic CFAR. The AI detector is a fully-convolutional dilated CNN "
        f"({det['n_params']:,} parameters, 35 x 35-cell receptive field, circular padding along Doppler) that outputs "
        f"a per-cell target probability. It was trained on {det['n_train_maps']:,} simulated maps in "
        f"{det['train_seconds'] / 60:.0f} minutes on two CPU cores."))
    S.append(P("<b>Fair-comparison protocol.</b> Each detector's threshold is calibrated on separate maps from the "
               f"same environment to the same cell-level Pfa = {det['pfa']:g}; a target is detected if its 3 x 3 "
               "neighbourhood crosses the threshold; false alarms are counted outside ±2 cells of any target. "
               f"Pd is measured on {det['noise']['n_targets_per_snr']} targets per SNR point. The realised Pfa on "
               f"the test maps stayed within {pr_lo:.1f}-{pr_hi:.1f}x of the design value for every detector."))
    S.append(fig("det_pd_vs_snr.png", W, "Figure 2 - Probability of detection vs SNR. Left: thermal noise only. "
                                         "Right: clutter environment with slow, closely-spaced and in-weather targets."))
    kr = [["Target type (clutter, SNR 4-10 dB)", "CA-CFAR", "OS-CFAR", "CNN"]]
    names = {"target": "Free-space", "slow": "Slow, |v| < 3 m/s",
             "pair": "Close pair (2-5 m apart)", "patch": "Inside weather clutter"}
    for k in ("target", "slow", "pair", "patch"):
        kr.append([names[k]] + [f"{kinds[m][k][0] * 100:.0f} %" for m in ("CA-CFAR", "OS-CFAR", "CNN")])
    t1 = table(kr, [50 * mm, 18 * mm, 18 * mm, 15 * mm])
    dr = [["Pfa robustness", "Realised Pfa", "x design"]]
    for k, v in drift.items():
        dr.append([k, f"{v:.1e}", f"{v / det['pfa']:.0f}x"])
    t2 = table(dr, [24 * mm, 22 * mm, 17 * mm])
    S.append(Table([[t1, t2]], colWidths=[105 * mm, W - 105 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                                         ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    S.append(P("Right table: thresholds calibrated in the noise-only environment and then applied unchanged in "
               "clutter (a mismatch that happens in the field).", "cap"))
    S.append(P("Findings", "h2"))
    S.extend(bullets([
        "<b>No benefit in white noise.</b> All three detectors reach Pd = 0.5 at the same SNR (≈ 0 dB). CFAR is "
        "already close to optimal when its assumptions hold; a network cannot beat that.",
        f"<b>Large benefit in clutter.</b> The CNN reaches Pd = 0.6 at {s60c} dB versus {s60o} dB for OS-CFAR "
        f"(a {gain60} dB gain). At {snr[i8]} dB it detects {pdc['CNN'][i8] * 100:.0f} % of targets while both CFARs "
        "detect almost none, because residual clutter around zero Doppler and weather edges forces the CFAR "
        "threshold, one value for the whole map, up to keep Pfa at 1e-4. "
        f"<b>Part of this is the threshold, not the detector:</b> with one threshold per Doppler bin OS-CFAR recovers to "
        f"{pdd['OS-CFAR'][i8] * 100:.0f} % at {snr[i8]} dB against {pdd['CNN'][i8] * 100:.0f} % for the CNN, and the gain at Pd 0.6 "
        f"stays {snr_at(pdd['OS-CFAR'], 0.6) - snr_at(pdd['CNN'], 0.6)} dB. The CNN learned the shape of clutter (extended along range, smooth) "
        "versus targets (compact) and can keep a low threshold.",
        f"<b>Better Pfa robustness in this test</b>: with thresholds from the noise environment, the CNN's false-alarm "
        f"rate rose {drift['CNN'] / det['pfa']:.0f}x in clutter vs {drift['CA-CFAR'] / det['pfa']:.0f}x for CA-CFAR. "
        "This is an empirical result for clutter types seen in training - it is not a guarantee (see Section 7).",
        f"<b>Hard cases remain hard</b>: targets inside weather clutter ({kinds['CNN']['patch'][0] * 100:.0f} %) and "
        f"slow walkers next to the clutter ridge ({kinds['CNN']['slow'][0] * 100:.0f} %) are still often missed; "
        "zero-Doppler clutter removal also suppresses hovering targets.",
        f"<b>Compute</b>: CA-CFAR {det['timing_ms_per_map']['CA-CFAR']:.1f} ms, OS-CFAR "
        f"{det['timing_ms_per_map']['OS-CFAR']:.0f} ms, CNN {det['timing_ms_per_map']['CNN (PyTorch)']:.0f} ms "
        f"(PyTorch) / {det['timing_ms_per_map']['CNN (NumPy)']:.0f} ms (NumPy) per frame on one laptop-class CPU core "
        "- the PyTorch version already fits the 15.4 ms frame on a CPU; an embedded NPU/FPGA would add margin.",
    ]))
    S.append(fig("det_example.png", W * 0.92, "Figure 3 - Example clutter map (per-channel SNR 6-8 dB). Top: raw. "
                                              "Bottom: after clutter removal with CFAR and CNN detections at Pfa 1e-4. "
                                              "The CNN also produces false alarms on residual clutter - Pfa is "
                                              "matched, not zero."))
    S.append(PageBreak())

    # ---------------- 3. DOA
    S.extend(banner("MODULE 2  ·  DIRECTION OF ARRIVAL", "3. Direction of arrival from a single snapshot",
                    f"<b>Takeaway:</b> maximum-likelihood-level accuracy, {spd:.1f}x (batch) to {spd1:.0f}x (single) faster, and clearly "
                    "better than one-point-calibrated MUSIC on imperfect hardware; ML still wins at 1.5° and below and after "
                    "hardware changes."))
    S.append(P(
        "One detection gives one snapshot: 32 complex values. Classical estimators: FFT beamforming, "
        "forward-backward spatially-smoothed MUSIC (20-element subarrays), and deterministic maximum likelihood "
        "(alternating projection) on either the exact model or a measured 0.1° calibration table - the strongest "
        "classical option, using the same information the network is trained on. The AI estimator is an MLP "
        "(1024-768-768-512-481) that maps the <b>phase-invariant outer product y y<super>H</super></b> to a spatial "
        "spectrum on a 0.25° grid; peaks are picked and refined by parabolic interpolation. An earlier version "
        "that used the raw snapshot failed (RMSE ≈ 4°) because the network had to learn invariance to the "
        "unknown source phase - a feature-engineering lesson, documented in the code."))
    S.append(P(f"Networks: trained in {doa['train_seconds'] / 60:.0f} minutes total on 2 CPU cores "
               f"({doa['iters']['main']:,} iterations x 256 freshly simulated snapshots; 1-2 sources, SNR -5 to 30 dB). "
               "'DL (unit)' is trained on the real unit's measured steering vectors (chamber calibration data); "
               "'DL (fine-tuned)' re-trains it for 4,000 iterations after an Rx failure.", "small"))
    S.append(fig("doa_overview.png", W * 0.93, "Figure 4 - Top: single-source RMSE vs SNR with the Cramér-Rao bound. "
                                        "Middle/bottom: probability that two equal sources are both estimated within "
                                        "half their separation (10 dB / 20 dB). Columns: ideal array, real unit, "
                                        "Rx failure."))
    S.append(PageBreak())
    S.append(P("Results at a glance", "h2"))
    tr = [["Two sources, 10 dB, one snapshot", "1.5°", "2.0°", "2.5°", "3.0°"]]
    idx = [seps.index(s) for s in (1.5, 2.0, 2.5, 3.0)]
    for scen, m in (("S1", "MUSIC"), ("S1", "DML"), ("S1", "DL"), ("S2", "MUSIC (cal.)"),
                    ("S2", "DML (cal. table)"), ("S2", "DL (ideal-trained)"), ("S2", "DL (unit)"),
                    ("S3", "DL (unit)"), ("S3", "DL (fine-tuned)")):
        lab = {"S1": "Ideal", "S2": "Real unit", "S3": "Rx failed"}[scen]
        tr.append([f"{lab} - {m}"] + [f"{doa[scen]['res10'][m][i] * 100:.0f} %" for i in idx])
    tt = [["Compute per snapshot", "ms"]] + [[k, f"{v:.3f}"] for k, v in tim.items()]
    S.append(Table([[table(tr, [56 * mm, 17 * mm, 17 * mm, 17 * mm, 17 * mm]), table(tt, [38 * mm, 14 * mm])]],
                   colWidths=[126 * mm, W - 126 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                             ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    S.append(Spacer(1, 6))
    S.append(P("Findings", "h2"))
    s2 = doa["S2"]["rmse"]
    k20 = doa["snr_db"].index(20)
    S.extend(bullets([
        "<b>Single target, ideal array: no benefit.</b> FFT is already the maximum-likelihood estimator and sits on "
        "the CRB; the network matches it but cannot beat it.",
        f"<b>Super-resolution</b>: on the ideal array at 10 dB, DL resolves targets 2° apart (0.56 x Rayleigh) "
        f"{doa['S1']['res10']['DL'][j2] * 100:.0f} % of the time vs {doa['S1']['res10']['MUSIC'][j2] * 100:.0f} % "
        f"for MUSIC. Deterministic ML remains better at 1-1.5° ({doa['S1']['res10']['DML'][j15] * 100:.0f} % vs "
        f"{doa['S1']['res10']['DL'][j15] * 100:.0f} % at 1.5°).",
        f"<b>Imperfect hardware is where DL shines</b>: on the real unit, a boresight calibration leaves MUSIC with an "
        f"RMSE floor of {s2['MUSIC (cal.)'][k20]:.2f}° and FFT {s2['FFT'][k20]:.2f}°, while the unit-trained network "
        f"follows the CRB ({s2['DL (unit)'][k20]:.3f}° at 20 dB) exactly like ML with a full calibration table. "
        f"The same network trained on the ideal model is no better than FFT ({s2['DL (ideal-trained)'][k20]:.2f}°): "
        "<b>the value comes from the unit-specific data, not from the network alone</b>.",
        f"<b>Cost</b>: the table mixes a batched network with estimators run one snapshot at a time. Like for like on one "
        f"thread, DL needs {tb['DL, batch'] * 1e3:.0f} µs vs {tb['ML, batch'] * 1e3:.0f} µs for vectorised ML ({spd:.1f}x), and "
        f"{tb['DL, one by one']:.1f} ms vs {tb['ML, loop']:.1f} ms one snapshot at a time ({spd1:.0f}x).",
        f"<b>Same calibration data, same result</b>: in 4,000 trials at 10 dB on the real unit, DL and ML with the calibration "
        f"table resolve {rb['2.0']['DL (unit)'] * 100:.0f} % and {rb['2.0']['ML (cal. table)'] * 100:.0f} % of 2° pairs, but "
        f"{rb['1.5']['DL (unit)'] * 100:.0f} % and {rb['1.5']['ML (cal. table)'] * 100:.0f} % of 1.5° pairs.",
        "<b>Robustness to change is a weakness</b>: after an Rx failure the classical estimators simply mask the dead "
        f"channels; the network degrades at low SNR (RMSE {doa['S3']['rmse']['DL (unit)'][2]:.1f}° vs "
        f"{doa['S3']['rmse']['DML (cal. table)'][2]:.2f}° at 0 dB) and needs re-training to recover.",
        f"<b>Partial generalisation</b>: trained with at most two sources, the network still resolves three sources "
        f"spaced ≥ 6° ({doa['S4']['res']['DL'][1] * 100:.0f} %), but only {doa['S4']['res']['DL'][0] * 100:.0f} % at 4° "
        "where MUSIC and ML reach 100 % (Figure 5).",
    ]))
    S.append(Table([[fig("doa_example.png", 105 * mm, "Figure 5a - Two drones 2° apart on the real unit (10 dB).", keep=False),
                     fig("doa_three_sources.png", 68 * mm, "Figure 5b - Three sources, network trained on ≤ 2.", keep=False)]],
                   colWidths=[110 * mm, W - 110 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                             ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    S.append(PageBreak())

    # ---------------- 4. Classification
    S.extend(banner("MODULE 3  ·  CLASSIFICATION", "4. Micro-Doppler classification",
                    f"<b>Takeaway:</b> {acc['CNN (images)'] * 100:.1f} % vs {acc['RF (features)'] * 100:.1f} % for "
                    "hand-crafted features, with the largest gain at low SNR; the CNN needs more training data and "
                    "misclassifies a class it has never seen."))
    S.append(P(
        "In track-dwell mode the radar looks at one target for 1 s at 18.2 kHz PRF. Each dwell becomes a "
        "<b>two-scale image</b>: a wide band (±143 m/s) that shows rotor-blade flashes, and a zoom band "
        "(±9 m/s around the tracked body velocity) that shows wing beats, gait and wheels. The CNN "
        "(3 conv layers + body speed) is compared with a Random Forest on 11 physically motivated features "
        "(Doppler extent, off-body energy, modulation frequency, entropy, ...) computed from the same images. "
        f"Training: {cls['n_train_per_class']:,} dwells per class, per-pulse SNR -10 to 20 dB, "
        f"{cls['train_seconds'] / 60:.0f} minutes on 2 CPU cores."))
    S.append(fig("cls_examples.png", W * 0.95, "Figure 6 - Example two-scale micro-Doppler images (top: wide band, bottom: "
                                        "body-centred zoom band)."))
    S.append(fig("cls_confusion.png", W * 0.8, "Figure 7 - Confusion matrices on 1,600 test dwells "
                                                "(random SNR, -10 to 20 dB)."))
    S.append(PageBreak())
    S.append(P("Robustness, data efficiency and unseen targets", "h2"))
    S.append(fig("cls_snr_data.png", W * 0.9, "Figure 8 - Accuracy vs SNR, and data efficiency (training samples per "
                                              "class)."))
    o = cls["ood"]
    sw = cls["snr_sweep"]
    de = cls["data_eff"]
    S.append(P("Findings", "h2"))
    S.extend(bullets([
        f"<b>Accuracy</b>: CNN {acc['CNN (images)'] * 100:.1f} % vs RF {acc['RF (features)'] * 100:.1f} %. "
        f"The gap is largest at low SNR ({sw['snr_db'][1]} dB: CNN {sw['CNN (images)'][1] * 100:.0f} % vs RF "
        f"{sw['RF (features)'][1] * 100:.0f} %), where hand-made thresholds on spectral extent become unreliable "
        "but the network still sees faint periodic structure.",
        f"<b>Data hunger</b>: with {de['n_per_class'][0]} examples per class the CNN reaches "
        f"{de['CNN (images)'][0] * 100:.0f} % vs {de['RF (features)'][0] * 100:.0f} % for the RF. "
        "Domain features encode prior knowledge; the network has to learn it from data.",
        "<b>Mostly silent failure on an unseen class</b>: fixed-wing drones (not in training) are classified as "
        + ", ".join(f"{k} {v * 100:.0f} %" for k, v in o["predicted_as"].items() if v > 0.01)
        + f". Mean confidence stays at {o['mean_max_softmax_ood'] * 100:.0f} % (vs {o['mean_max_softmax_in'] * 100:.0f} % "
        "on known classes), so a confidence gate keeping 95 % of known targets flags only "
        f"{o['ood_flagged_frac'] * 100:.0f} % of them. An open-set / rejection mechanism is required before use.",
        f"<b>Compute</b>: {cls['timing_ms']['CNN (NumPy)']:.1f} ms per dwell (NumPy) - negligible next to the 1 s dwell.",
    ]))
    S.append(PageBreak())

    # ---------------- 5. benefits & limits
    S.extend(banner("SUMMARY", "5. Benefits and limitations of AI in this radar"))
    br = [["Where AI added value", "Evidence in this project"],
          ["Non-Gaussian, structured interference (clutter edges, weather, close targets)",
           f"+{gain60} dB detection gain in clutter at equal Pfa"],
          ["Hardware imperfections that are hard to model (coupling, radome)",
           "DL follows the CRB on the real unit; boresight-calibrated MUSIC floors at "
           f"{s2['MUSIC (cal.)'][k20]:.2f}°"],
          ["Replacing expensive optimal estimators", f"ML-level DOA accuracy, "
                                                     f"{tim['DML (cal. table)'] / tim['DL (NumPy, batch)']:.0f}x less compute"],
          ["Patterns that are hard to describe with rules", f"micro-Doppler accuracy {dcls:+.1f} pt vs features at the same input"]]
    S.append(table(br, [80 * mm, W - 80 * mm]))
    S.append(Spacer(1, 8))
    lr = [["Limitation", "What was observed / why it matters"],
          ["No gain when the classical model is correct", "Pure noise detection; single-target DOA on an ideal array"],
          ["No constant-false-alarm guarantee", "CNN thresholds are empirical; Pfa must be re-verified for every "
                                                "new environment (Section 2)"],
          ["Training distribution defines the operating envelope",
           "Rx failure needs re-training; ≥ 3 close sources fail; unseen class misclassified with high confidence"],
          ["Simulation-to-reality gap", "All data are simulated. Real clutter statistics, multipath, interference and "
                                        "measured micro-Doppler will differ; a measured-data validation is the next step"],
          ["Data and labelling cost", "Unit-specific DOA needs chamber data per unit; classifiers need labelled "
                                      "dwells per class (CNN needs more than features)"],
          ["Explainability / certification", "A learned detector or classifier is harder to verify and certify than a "
                                             "CFAR or an ML estimator - critical for defence products"]]
    S.append(table(lr, [62 * mm, W - 62 * mm]))
    S.append(Spacer(1, 8))
    S.append(P("What a production version would need", "h2"))
    S.extend(bullets([
        "Measured data (anechoic-chamber calibration sweeps, recorded clutter, labelled drone/bird dwells) to "
        "fine-tune and, above all, to validate.",
        "Hybrid designs: keep CFAR as a guaranteed fallback or as a gate, use DL to provide the initial estimate for a "
        "short ML refinement, add an open-set reject class.",
        "Monitoring: online Pfa estimation, input-distribution drift checks, channel-health checks that trigger "
        "re-calibration or fine-tuning.",
        "Real-time implementation: quantised models on the radar's FPGA/SoC/NPU; the networks here are small "
        f"({det['n_params'] / 1e3:.1f} k, {n_doa / 1e6:.1f} M and {n_cls / 1e3:.0f} k parameters).",
    ]))

    # ---------------- 6. how to use
    S.append(PageBreak())
    S.extend(banner("USAGE", "6. How to use the code and the dashboard"))
    S.append(P("Live dashboard: <b>xband-radar-ai.streamlit.app</b>  ·  Code: <b>github.com/every1320/xband-radar-ai</b>. "
               "Requirements: Python 3.10+, no GPU. The dashboard runs on NumPy only; PyTorch is needed only for "
               "re-training."))
    S.append(P("git clone https://github.com/every1320/xband-radar-ai<br/>cd xband-radar-ai<br/>"
               "pip install -r requirements.txt            # dashboard only<br/>"
               "streamlit run app.py<br/><br/>"
               "pip install -r requirements-train.txt      # + PyTorch, matplotlib, pytest<br/>"
               "python scripts/train_detection.py          # ~15 min (2 cores)<br/>"
               "python scripts/train_doa.py                # ~25 min<br/>"
               "python scripts/train_classifier.py         # ~10 min<br/>"
               "python scripts/check_baselines.py          # ~5 min<br/>"
               "python scripts/make_figures.py; python scripts/build_report.py<br/>"
               "python -m pytest -q                        # simulator + NumPy/PyTorch parity tests"
               .replace("  ", "&nbsp;&nbsp;"), "code"))
    ur = [["Dashboard tab", "What you can do"],
          ["Overview", "Radar parameters, processing chain, headline numbers"],
          ["End-to-end demo", "Pick or edit a scene (class, range, velocity, angle, SNR), toggle clutter and the "
                              "real-unit array; see raw/processed RD maps, CFAR vs CNN detections, FFT vs DL angles "
                              "and RF vs CNN class probabilities for every detection"],
          ["1 · Detection", "Pd curves, Pd by target type, Pfa robustness, compute time"],
          ["2 · DOA", "RMSE/resolution curves for each scenario; interactive two-source test with all estimators"],
          ["3 · Classification", "Confusion matrices, SNR and data-efficiency curves, unseen-class test, "
                                 "interactive dwell generator"],
          ["Benefits & limits", "The summary of Section 5"]]
    S.append(table(ur, [34 * mm, W - 34 * mm]))
    S.append(Spacer(1, 6))
    S.append(P("Repository layout: <font face='Courier'>radar_ai/</font> (config, simulator, array model, classical "
               "DSP, detection/DOA/micro-Doppler modules, NumPy inference, end-to-end pipeline), "
               "<font face='Courier'>scripts/</font> (training, evaluation, figures, this report), "
               "<font face='Courier'>models/</font> (trained weights as .npz), <font face='Courier'>results/</font> "
               "(JSON metrics, figures), <font face='Courier'>tests/</font>.", "small"))

    # ---------------- 7. validity
    S.extend(banner("VALIDITY", "7. Validity checks and known limitations of this study"))
    S.extend(bullets([
        "Every comparison uses the same simulated data, the same Pfa or success criterion, and separate calibration, "
        "training and test sets (distinct random seeds).",
        "Classical baselines were given their usual advantages: oracle source count for MUSIC/ML/FFT, a measured "
        "calibration table for ML, clutter removal before CFAR. Not implemented: clutter-map CFAR over many scans, "
        "adaptive MTI/STAP, sparse Bayesian DOA - these could narrow some gaps.",
        "The deployed NumPy models were checked against PyTorch (max. difference < 1e-4).",
        "Simplifications: no range migration within a frame (< 0.5 m), no multipath, no element pattern beyond the "
        "distortion model, no phase noise, simplified kinematic micro-Doppler models.",
        "Results are from one simulated radar and one random hardware unit; numbers indicate trends and relative "
        "behaviour, not field performance.",
    ]))
    return S


def main():
    out = ROOT / "docs" / "xband_radar_ai_report.pdf"
    doc = BaseDocTemplate(str(out), pagesize=A4, leftMargin=M_L, rightMargin=M_R, topMargin=M_T,
                          bottomMargin=M_B, title="X-band Radar AI - technical report", author="Jaeyoung Kim")
    frame = Frame(M_L, M_B, W, PAGE_H - M_T - M_B, id="f", leftPadding=0, rightPadding=0, topPadding=0,
                  bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", [frame], onPage=on_cover),
                          PageTemplate("body", [frame], onPage=on_page)])
    story = [NextPageTemplate("body")] + build()
    doc.build(story)
    print("wrote", out)


if __name__ == "__main__":
    main()
