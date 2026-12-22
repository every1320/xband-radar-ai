"""X-band Radar AI - Streamlit dashboard.

Run locally:  streamlit run app.py
All inference is NumPy-only (no PyTorch needed at run time).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from radar_ai import doa as A
from radar_ai import dsp
from radar_ai import microdoppler as M
from radar_ai.array import ArrayModel, random_unit
from radar_ai.config import DEFAULT as CFG
from radar_ai.nn_numpy import MODEL_DIR, DoaNP
from radar_ai.pipeline import PRESETS, Pipeline, SceneTarget

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
st.set_page_config(page_title="X-band Radar AI", page_icon="📡", layout="wide")

CLASSIC, AI, CLASSIC2, GREY = "#2E86C1", "#E67E22", "#1B4F72", "#7F8C8D"
COLORS = {"CA-CFAR": GREY, "OS-CFAR": CLASSIC, "CNN": AI, "FFT": GREY, "MUSIC": CLASSIC,
          "MUSIC (cal.)": CLASSIC2, "DML (cal. table)": "#5B2C6F", "DML": "#5B2C6F",
          "DL": AI, "DL (unit)": AI, "DL (ideal-trained)": "#F5B041", "DL (fine-tuned)": "#C0392B",
          "FFT (cal., masked)": GREY, "RF (features)": CLASSIC, "CNN (images)": AI, "CRB": "#000000"}


@st.cache_data
def load(name):
    return json.loads((RES / name).read_text())


@st.cache_resource
def pipeline():
    return Pipeline()


@st.cache_resource
def doa_models():
    return {k: DoaNP(MODEL_DIR / f"doa_{k}.npz") for k in ("ideal", "unit", "unit_failed")}


@st.cache_resource
def arrays():
    u = random_unit(CFG, seed=7)
    return {"ideal": ArrayModel(CFG), "unit": u, "unit_failed": u.with_failed_rx((5,))}


@st.cache_resource
def calib(name):
    """Boresight correction of the current state + chamber table of the healthy unit
    (dead channels masked), exactly as in scripts/train_doa.py scenario S3."""
    rng = np.random.default_rng(11)
    arr = arrays()[name]
    corr, mask = A.boresight_calibration(rng, arr)
    table_src = arrays()["unit"] if name == "unit_failed" else arr
    grid, D = A.calibration_table(rng, table_src)
    return corr, mask, grid, D * mask[:, None]


det, doa, cls = load("detection.json"), load("doa.json"), load("classification.json")
chk = load("baseline_checks.json")          # stronger classical settings (scripts/check_baselines.py)


def line_fig(x, series: dict, title, xt, yt, logy=False, h=340, yrange=None, vline=None):
    fig = go.Figure()
    for k, v in series.items():
        dash = "dash" if k == "CRB" else None
        fig.add_trace(go.Scatter(x=x, y=v, name=k, mode="lines" if k == "CRB" else "lines+markers",
                                 line=dict(color=COLORS.get(k, GREY), dash=dash)))
    if vline is not None:
        fig.add_vline(x=vline[0], line_dash="dot", annotation_text=vline[1])
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=h,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    if logy:
        fig.update_yaxes(type="log")
    if yrange:
        fig.update_yaxes(range=yrange)
    return fig


def rd_fig(P, title, cells=None, dets=None, zmin=-5, zmax=45, h=330):
    vel = CFG.velocity_axis()
    rng_ax = CFG.range_axis()
    fig = go.Figure(go.Heatmap(z=10 * np.log10(np.maximum(P, 1e-3)), x=rng_ax, y=vel, colorscale="Viridis",
                               zmin=zmin, zmax=zmax, colorbar=dict(title="dB", len=0.8)))
    if cells:
        fig.add_trace(go.Scatter(x=[c[1] * CFG.range_res for c in cells],
                                 y=[(c[0] - CFG.n_loops // 2) * CFG.v_res for c in cells], mode="markers",
                                 name="truth", marker=dict(symbol="circle-open", size=14, color="red", line=dict(width=2))))
    for name, dl in (dets or {}).items():
        fig.add_trace(go.Scatter(x=[r * CFG.range_res for _, r, _ in dl],
                                 y=[(d - CFG.n_loops // 2) * CFG.v_res for d, _, _ in dl], mode="markers", name=name,
                                 marker=dict(symbol="x" if name == "CNN" else "cross-thin", size=9,
                                             color=COLORS[name], line=dict(width=2, color=COLORS[name]))))
    fig.update_layout(title=title, xaxis_title="Range [m]", yaxis_title="Radial velocity [m/s] (+ receding)",
                      height=h, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.3))
    return fig


# =============================================================== header
st.title("📡 X-band Radar AI")
st.caption("FMCW TDM-MIMO surveillance radar (9.5 GHz, 4Tx x 8Rx = 32 virtual elements) - "
           "where deep learning helps detection, direction-finding and classification, and where it does not.")

tabs = st.tabs(["Overview", "End-to-end demo", "1 · Detection", "2 · Direction of arrival",
                "3 · Classification", "Benefits & limits"])

# =============================================================== overview
with tabs[0]:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("What this project does")
        st.markdown(
            "A physics-based simulator generates raw ADC data of an X-band FMCW radar "
            "(targets, ground/weather clutter, hardware errors, micro-Doppler). The full classical "
            "chain is implemented, and at **three stages** a neural network is compared with the "
            "classical method **on identical data with identical false-alarm/accuracy criteria**:")
        st.markdown(
            "| Stage | Classical baseline | AI method |\n|---|---|---|\n"
            "| Detection | CA-CFAR, OS-CFAR (after zero-Doppler clutter removal) | Dilated fully-convolutional CNN on the RD map |\n"
            "| Direction of arrival | FFT beamforming, FBSS-MUSIC, deterministic ML with a calibration table | MLP: one snapshot -> spatial spectrum |\n"
            "| Classification | 11 hand-crafted micro-Doppler features + Random Forest | 2-scale micro-Doppler CNN |")
        st.graphviz_chart(
            """digraph{rankdir=LR; node[shape=box,style="rounded,filled",fillcolor="#EBF5FB",fontname=Helvetica,fontsize=10];
            adc[label="Raw ADC\\n32 ch x 64 chirps x 512"]; scr[label="Static clutter\\nremoval"]; rd[label="Range-Doppler\\n+ NCI"];
            det[label="Detection\\nCFAR | CNN",fillcolor="#FDEBD0"]; tdm[label="TDM phase\\ncompensation"];
            doa[label="DOA\\nFFT/MUSIC/DML | DL",fillcolor="#FDEBD0"]; md[label="Track-dwell\\nmicro-Doppler"];
            cls[label="Classification\\nRF | CNN",fillcolor="#FDEBD0"];
            adc->scr->rd->det->tdm->doa; det->md->cls}""")
    with c2:
        st.subheader("Radar parameters")
        st.table(pd.DataFrame(CFG.summary().items(), columns=["Parameter", "Value"]).set_index("Parameter"))
    st.subheader("Headline results")
    m = st.columns(4)
    dn = det["clutter"]
    i8 = dn["snr_db"].index(8) if 8 in dn["snr_db"] else len(dn["snr_db"]) // 2
    pdd = chk["detection_clutter"]["pd"]["per_doppler"]
    m[0].metric("Pd in clutter @ 8 dB, Pfa 1e-4", f"{pdd['CNN'][i8] * 100:.0f} %",
                f"{(pdd['CNN'][i8] - pdd['OS-CFAR'][i8]) * 100:+.0f} pt vs OS-CFAR",
                help="One threshold per Doppler bin for every detector (scripts/check_baselines.py).")
    j2 = doa["seps"].index(2.0)
    r2 = doa["S2"]["res10"]
    m[1].metric("Resolve 2 targets 2° apart (real unit, 10 dB)", f"{r2['DL (unit)'][j2] * 100:.0f} %",
                f"{(r2['DL (unit)'][j2] - r2['MUSIC (cal.)'][j2]) * 100:+.0f} pt vs MUSIC (cal.)",
                help="MUSIC uses a one-point calibration. ML with the full calibration table resolves "
                     f"{chk['doa']['resolution_10dB_4000_trials']['2.0']['ML (cal. table)'] * 100:.0f} %.")
    t = chk["doa"]["timing_ms_per_snapshot_1_thread"]
    m[2].metric("DOA compute per snapshot (batch)", f"{t['DL, batch'] * 1e3:.0f} µs",
                f"{t['ML, batch'] / t['DL, batch']:.1f}x faster than vectorised ML", delta_color="normal")
    m[3].metric("Micro-Doppler accuracy (4 classes)", f"{cls['acc']['CNN (images)'] * 100:.1f} %",
                f"{(cls['acc']['CNN (images)'] - cls['acc']['RF (features)']) * 100:+.1f} pt vs RF")
    st.info("All numbers come from simulated data. They show *relative* behaviour of methods under "
            "controlled conditions, not field performance. See 'Benefits & limits'.")

# =============================================================== end-to-end
with tabs[1]:
    st.subheader("End-to-end: one frame through the whole chain")
    c = st.columns([1.3, 1, 1, 0.8])
    preset = c[0].selectbox("Scene", list(PRESETS))
    clutter = c[1].toggle("Ground + weather clutter", True)
    unit = c[2].selectbox("Array", ["ideal", "unit"], format_func=lambda s: {"ideal": "Ideal array",
                          "unit": "Real unit (errors)"}[s])
    seed = c[3].number_input("Seed", 0, 9999, 3)
    with st.expander("Edit targets"):
        df = pd.DataFrame([t.__dict__ for t in PRESETS[preset]])
        df = st.data_editor(df, num_rows="dynamic", column_config={
            "cls": st.column_config.SelectboxColumn("class", options=M.CLASSES),
            "r": st.column_config.NumberColumn("range [m]", min_value=5.0, max_value=505.0),
            "v": st.column_config.NumberColumn("v [m/s]", min_value=-32.0, max_value=32.0),
            "az": st.column_config.NumberColumn("az [deg]", min_value=-55.0, max_value=55.0),
            "snr_db": st.column_config.NumberColumn("SNR [dB]", min_value=-15.0, max_value=40.0),
            "md_snr_db": st.column_config.NumberColumn("dwell SNR [dB]", min_value=-15.0, max_value=30.0)})
    targets = [SceneTarget(**{k: (str(v) if k == "cls" else float(v)) for k, v in row.items()})
               for row in df.to_dict("records") if row.get("cls") in M.CLASSES]
    out = pipeline().run(targets, clutter, unit, int(seed))
    cc = st.columns(2)
    cc[0].plotly_chart(rd_fig(out["P_raw"], "NCI Range-Doppler map - raw", out["cells"], zmax=55),
                       width="stretch")
    cc[1].plotly_chart(rd_fig(out["P"], "After clutter removal + detections", out["cells"],
                              {k: out["dets"][k] for k in ("CA-CFAR", "CNN")}), width="stretch")
    nt = len(out["cells"])
    hits = {}
    for k, dl in out["dets"].items():
        matched = sum(any(abs((d - cd[0] + 32) % 64 - 32) <= 1.5 and abs(r - cd[1]) <= 1.5 for d, r, _ in dl)
                      for cd in out["cells"])
        hits[k] = (matched, len(dl))
    st.caption(" | ".join(f"**{k}**: {h[0]}/{nt} targets hit, {h[1]} detections reported" for k, h in hits.items())
               + f" (thresholds calibrated for Pfa = 1e-4 in the '{'clutter' if clutter else 'noise'}' environment)")
    rows = out["rows"]
    if rows:
        tab = pd.DataFrame([{
            "range [m]": f"{r['range_m']:.0f}", "v [m/s]": f"{r['vel']:+.1f}",
            "true az": ", ".join(f"{t.az:.1f}" for t in r["truth"]) or "- (false alarm)",
            "az FFT": ", ".join(f"{a:.1f}" for a in r["az_fft"]),
            "az DL": ", ".join(f"{a:.1f}" for a in r["az_dl"]),
            "true class": r["cls"] or "-",
            "RF": M.CLASSES[int(np.argmax(r["p_rf"]))] if "p_rf" in r else "-",
            "CNN": M.CLASSES[int(np.argmax(r["p_cnn"]))] if "p_cnn" in r else "-",
        } for r in rows])
        st.dataframe(tab, width="stretch", hide_index=True)
        sel = st.selectbox("Inspect detection", range(len(rows)),
                           format_func=lambda i: f"#{i}: {rows[i]['range_m']:.0f} m, {rows[i]['vel']:+.1f} m/s")
        r = rows[sel]
        cc = st.columns([1.2, 1])
        f = go.Figure()
        f.add_trace(go.Scatter(x=dsp.ANG_GRID_FINE, y=10 * np.log10(r["spec_fft"] + 1e-6), name="FFT beam",
                               line=dict(color=GREY)))
        f.add_trace(go.Scatter(x=A.GRID, y=r["spec_dl"], name="DL spectrum", yaxis="y2", line=dict(color=AI)))
        for t in r["truth"]:
            f.add_vline(x=t.az, line_dash="dot", line_color="red")
        f.update_layout(title="Angle spectra (red = truth)", height=300, xaxis_title="Azimuth [deg]",
                        yaxis=dict(title="FFT [dB]", range=[-30, 1]),
                        yaxis2=dict(title="DL output", overlaying="y", side="right", range=[0, 1.05]),
                        margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.3))
        cc[0].plotly_chart(f, width="stretch")
        if "img" in r:
            fig = make_subplots(1, 2, subplot_titles=("wide band", "zoom band"))
            fig.add_trace(go.Heatmap(z=r["img"][0], x=np.linspace(0, .9, 64), y=M.wide_axis(), colorscale="Magma",
                                     showscale=False), 1, 1)
            fig.add_trace(go.Heatmap(z=r["img"][1], x=np.linspace(0, .9, 64), y=M.zoom_axis(), colorscale="Magma",
                                     showscale=False), 1, 2)
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            cc[1].plotly_chart(fig, width="stretch")
            cc[1].caption("Class probabilities - CNN: " + ", ".join(
                f"{c} {p * 100:.0f}%" for c, p in zip(M.CLASSES, r["p_cnn"])) + "  |  RF: " + ", ".join(
                f"{c} {p * 100:.0f}%" for c, p in zip(M.CLASSES, r["p_rf"])))

# =============================================================== detection
with tabs[2]:
    st.subheader("Detection on the Range-Doppler map: CFAR vs CNN")
    st.markdown(
        f"Each detector's threshold is calibrated on separate maps of the same environment to the **same "
        f"cell-level Pfa = {det['pfa']:g}**, then Pd is measured on {det['noise']['n_targets_per_snr']} "
        f"targets per SNR point. SNR is per virtual channel in the RD cell (32 channels are integrated "
        f"non-coherently). Training: {det['n_train_maps']} simulated maps, {det['train_seconds'] / 60:.0f} min on "
        f"2 CPU cores; network: {det['n_params']:,} parameters.")
    cc = st.columns(2)
    for col, env, ttl in ((cc[0], "noise", "Noise only"), (cc[1], "clutter", "Clutter + close / slow / in-weather targets")):
        col.plotly_chart(line_fig(det[env]["snr_db"], det[env]["pd"], ttl, "Per-channel SNR [dB]", "Pd",
                                  yrange=[0, 1.02]), width="stretch")
    cc = st.columns(2)
    kinds = det["clutter"]["pd_by_kind"]
    names = {"target": "free-space", "slow": "slow (|v|<3 m/s)", "pair": "close pair (2-5 m)", "patch": "inside weather"}
    cc[0].markdown("**Pd by target type, clutter environment, SNR 4-10 dB**")
    cc[0].dataframe(pd.DataFrame({k: {names.get(t, t): f"{v[0] * 100:.0f} %" for t, v in d.items()}
                                  for k, d in kinds.items()}), width="stretch")
    cc[1].markdown("**False-alarm robustness**: thresholds calibrated in *noise* applied in *clutter*")
    cc[1].dataframe(pd.DataFrame({"realised Pfa": {k: f"{v:.1e}" for k, v in det["pfa_drift_noise_to_clutter"].items()},
                                  "x design": {k: f"{v / det['pfa']:.0f}x" for k, v in det["pfa_drift_noise_to_clutter"].items()}}),
                    width="stretch")
    cc[1].markdown("**Run time per 64x512 map**: " + ", ".join(f"{k} {v:.1f} ms" for k, v in det["timing_ms_per_map"].items()))
    st.image(str(RES / "figures" / "det_example.png"), caption="Example clutter map, per-channel SNR 6-8 dB (red circles = truth; markers = detections at Pfa 1e-4)")

# =============================================================== DOA
with tabs[3]:
    st.subheader("Single-snapshot direction of arrival")
    st.markdown(
        f"One detection gives **one snapshot** (32 virtual channels). Rayleigh resolution is "
        f"{doa['rayleigh_deg']:.1f}°. The 'real unit' has Tx/Rx gain-phase errors "
        f"({doa['unit']['phase_err_rms_deg']:.0f}° rms), Rx mutual coupling ({doa['unit']['coupling_adjacent_db']:.0f} dB) "
        f"and angle-dependent radome/element-pattern distortion ({doa['unit']['pattern_phase_rms_deg']:.0f}° rms).")
    scen = st.radio("Scenario", ["S1", "S2", "S3"], horizontal=True, format_func=lambda s: {
        "S1": "S1 · ideal array", "S2": "S2 · real unit", "S3": "S3 · Rx failure in the field"}[s])
    r = doa[scen]
    rm = {k: v for k, v in r["rmse"].items() if k != "outlier_rate"}
    cc = st.columns(3)
    cc[0].plotly_chart(line_fig(doa["snr_db"], rm, "One source: RMSE", "Per-element SNR [dB]", "RMSE [deg]", logy=True),
                       width="stretch")
    cc[1].plotly_chart(line_fig(doa["seps"], r["res10"], "Two sources @10 dB: P(resolved)", "Separation [deg]",
                                "P(resolved)", yrange=[0, 1.02], vline=(doa["rayleigh_deg"], "Rayleigh")),
                       width="stretch")
    cc[2].plotly_chart(line_fig(doa["seps"], r["res20"], "Two sources @20 dB: P(resolved)", "Separation [deg]",
                                "P(resolved)", yrange=[0, 1.02], vline=(doa["rayleigh_deg"], "Rayleigh")),
                       width="stretch")
    st.markdown("**Try it** - two sources, one snapshot")
    c = st.columns(4)
    sep = c[0].slider("Separation [deg]", 0.5, 10.0, 2.0, 0.5)
    snr = c[1].slider("SNR [dB]", -5, 30, 10)
    arr_name = c[2].selectbox("Array ", ["ideal", "unit", "unit_failed"], index=1)
    s2 = c[3].number_input("Seed ", 0, 9999, 1)
    rng = np.random.default_rng(int(s2))
    arr = arrays()[arr_name]
    ang = A.draw_angles(rng, 1, 2, sep=sep, ang_lim=40)
    y = A.make_snapshots(rng, arr, ang, snr)[0]
    corr, mask, grid, D = calib(arr_name)
    mdl = doa_models()["ideal" if arr_name == "ideal" else ("unit" if arr_name == "unit" else "unit_failed")]
    spec_dl = mdl.spectrum(y)[0]
    sf = dsp.bartlett_spectrum(y * corr, CFG.virt_pos, mask=mask)
    est = {"FFT": dsp.pick_peaks(sf, dsp.ANG_GRID_FINE, 2),
           "DML (cal. table)": A.est_dml_ap(y * mask, 2, D, grid),
           "DL": dsp.pick_peaks(spec_dl, A.GRID, 2)}
    f = go.Figure()
    f.add_trace(go.Scatter(x=dsp.ANG_GRID_FINE, y=sf / sf.max(), name="FFT beam (calibrated)", line=dict(color=GREY)))
    if arr_name != "unit_failed":
        sm = dsp.fbss_music_spectrum(y * corr, 2)
        est["MUSIC (cal.)"] = dsp.pick_peaks(sm, dsp.ANG_GRID_FINE, 2)
        f.add_trace(go.Scatter(x=dsp.ANG_GRID_FINE, y=sm / sm.max(), name="MUSIC (cal.)", line=dict(color=CLASSIC)))
    f.add_trace(go.Scatter(x=A.GRID, y=spec_dl, name="DL", line=dict(color=AI, width=2.5)))
    for a in ang[0]:
        f.add_vline(x=a, line_dash="dot", line_color="red")
    f.update_layout(height=320, xaxis_title="Azimuth [deg]", yaxis_title="normalised spectrum",
                    xaxis_range=[ang[0].mean() - 15, ang[0].mean() + 15], margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(f, width="stretch")
    st.write("Truth: " + ", ".join(f"{a:.2f}°" for a in ang[0]) + " - " + " | ".join(
        f"**{k}**: " + ", ".join(f"{a:.2f}°" for a in v) +
        (" ✅" if np.all(np.abs(np.sort(v) - ang[0]) < sep / 2) else " ❌") for k, v in est.items()))
    cc = st.columns(2)
    cc[0].plotly_chart(line_fig(doa["S4"]["seps"], doa["S4"]["res"], "S4 · three sources (DL trained on <= 2)",
                                "Spacing [deg]", "P(all resolved)", yrange=[0, 1.02]), width="stretch")
    cc[1].markdown("**Compute per snapshot** (single thread, NumPy)")
    cc[1].dataframe(pd.DataFrame({"ms": {k: f"{v:.3f}" for k, v in chk["doa"]["timing_ms_per_snapshot_1_thread"].items()}}),
                    width="stretch")

# =============================================================== classification
with tabs[4]:
    st.subheader("Micro-Doppler classification: drone · bird · human · vehicle")
    st.markdown(
        "Track-dwell mode: single Tx, 18.2 kHz PRF, 1 s dwell. The image has two channels - a **wide band** "
        "(±143 m/s) that captures rotor-blade flashes and a **zoom band** (±9 m/s around the body) that captures "
        "wing beats, gait and wheels. The Random-Forest baseline uses 11 hand-crafted features from the same images.")
    cc = st.columns(2)
    cc[0].image(str(RES / "figures" / "cls_confusion.png"))
    sw = cls["snr_sweep"]
    cc[1].plotly_chart(line_fig(sw["snr_db"], {k: np.array(sw[k]) * 100 for k in ("RF (features)", "CNN (images)")},
                                "Accuracy vs per-pulse SNR", "SNR [dB]", "Accuracy [%]", yrange=[0, 101]),
                       width="stretch")
    cc = st.columns(2)
    de = cls["data_eff"]
    cc[0].plotly_chart(line_fig(de["n_per_class"], {k: np.array(de[k]) * 100 for k in ("RF (features)", "CNN (images)")},
                                "Data efficiency", "Training samples per class", "Accuracy [%]", yrange=[0, 101]),
                       width="stretch")
    o = cls["ood"]
    cc[1].markdown("**Unseen class (fixed-wing drone) - out-of-distribution test**")
    cc[1].dataframe(pd.DataFrame({"CNN predicts": {k: f"{v * 100:.0f} %" for k, v in o["predicted_as"].items()},
                                  "RF predicts": {k: f"{v * 100:.0f} %" for k, v in o["rf_predicted_as"].items()}}),
                    width="stretch")
    cc[1].caption(f"Mean CNN confidence: {o['mean_max_softmax_ood'] * 100:.0f} % on the unseen class vs "
                  f"{o['mean_max_softmax_in'] * 100:.0f} % on known classes; a confidence gate that keeps 95 % of "
                  f"known targets flags only {o['ood_flagged_frac'] * 100:.0f} % of fixed-wing drones.")
    st.markdown("**Try it**")
    c = st.columns(4)
    kind = c[0].selectbox("Target", M.CLASSES + ["fixed_wing"])
    snr = c[1].slider("Per-pulse SNR [dB]", -15, 25, 5)
    s3 = c[2].number_input("Seed  ", 0, 9999, 2)
    rng = np.random.default_rng(int(s3))
    x, meta = M.signature(kind, rng, float(snr))
    v_est = meta["v"] + rng.normal(0, 0.3)
    img = M.images(x, v_est)
    p_cnn = pipeline().cls.proba(img, v_est)
    p_rf = pipeline().rf.predict_proba(M.features(img, v_est)[None])[0]
    c[3].metric("Body velocity", f"{meta['v']:+.1f} m/s")
    cc = st.columns([1.6, 1])
    fig = make_subplots(1, 2, subplot_titles=("wide band (±143 m/s)", "zoom band (body-centred, ±9 m/s)"))
    fig.add_trace(go.Heatmap(z=img[0], x=np.linspace(0, .9, 64), y=M.wide_axis(), colorscale="Magma", showscale=False), 1, 1)
    fig.add_trace(go.Heatmap(z=img[1], x=np.linspace(0, .9, 64), y=M.zoom_axis(), colorscale="Magma", showscale=False), 1, 2)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    cc[0].plotly_chart(fig, width="stretch")
    pf = go.Figure([go.Bar(name="RF (features)", x=M.CLASSES, y=p_rf, marker_color=CLASSIC),
                    go.Bar(name="CNN (images)", x=M.CLASSES, y=p_cnn, marker_color=AI)])
    pf.update_layout(barmode="group", height=320, yaxis_range=[0, 1], title="Class probabilities",
                     margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
    cc[1].plotly_chart(pf, width="stretch")

# =============================================================== benefits & limits
with tabs[5]:
    st.subheader("Where AI helps - and where it does not")
    st.markdown((ROOT / "docs" / "benefits_limits.md").read_text())
