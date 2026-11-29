"""NASA/Braun-inspired Streamlit workbench for developmental behavioral coding."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
try:
    import streamlit_shadcn_ui as ui
except ImportError:  # Native metric fallback keeps local installs usable before extras are installed.
    ui = None

from analyze_coding import mapping_comparison, simulate_vocabulary_acquisition
from coder import (COLUMNS, analyze_webcam_image, demo_data, event_log,
                   synthetic_scene_sequence, video_data)

st.set_page_config(page_title="Behavioral Coding Workbench", page_icon="◉", layout="wide")
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] { font-family:'IBM Plex Sans',sans-serif; }
.stApp { background:#F4F3EF; color:#18181B; }
[data-testid="stAppViewContainer"] .main { background:#F4F3EF !important; color:#18181B !important; color-scheme:light; }
[data-testid="stHeader"] { background:rgba(244,243,239,.96); }
[data-testid="stRadio"], [data-testid="stRadio"] * { color:#18181B !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"], [data-testid="stAlert"] * { color:#18181B !important; }
[data-testid="stSidebar"] { background:#18181B !important; color-scheme:dark; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label * { color:#F4F3EF !important; }
[data-testid="stSidebar"] > div { background:#18181B !important; }
.block-container { padding-top:1.8rem; max-width:1440px; }
h1,h2,h3,[data-testid="stHeading"] { font-family:'IBM Plex Sans',sans-serif !important; color:#18181B; letter-spacing:-.025em; font-weight:600; }
h1 { font-size:2.7rem !important; line-height:1.02 !important; }
h2 { font-size:1.5rem !important; }
[data-testid="stMetric"] { background:#FFFFFF; border:1.5px solid #D6D3D1; border-radius:4px; padding:18px 16px 14px; min-height:112px; box-sizing:border-box; overflow:visible; }
[data-testid="stMetricLabel"] { color:#18181B; text-transform:uppercase; letter-spacing:.035em; font-size:.74rem; line-height:1.35; white-space:normal; overflow-wrap:anywhere; margin-bottom:.3rem; }
[data-testid="stMetricValue"] { font-family:'IBM Plex Mono',monospace; font-variant-numeric:tabular-nums; }
.st-key-kpi-row { padding:.35rem .1rem .5rem; overflow:visible; }
.st-key-kpi-row [data-testid="stColumn"], .st-key-kpi-row [data-testid="stElementContainer"] { overflow:visible !important; }
.st-key-kpi-row [data-testid="stElementContainer"] { padding-top:5px; min-height:112px; }
.lab-kicker { color:#0369A1; text-transform:uppercase; letter-spacing:.12em; font:500 .75rem 'IBM Plex Mono',monospace; }
.lab-subtitle { color:#57534E; max-width:880px; font-size:.98rem; }
.lab-note { color:#57534E; font-size:.88rem; }
.section-index { border-top:1.5px solid #D6D3D1; padding-top:.65rem; margin:.8rem 0 .35rem; color:#57534E; font:500 .76rem 'IBM Plex Mono',monospace; letter-spacing:.05em; }
.frame-readout { color:#18181B; font:600 .92rem 'IBM Plex Mono',monospace; font-variant-numeric:tabular-nums; }
div[data-testid="stSlider"] p, code, [data-testid="stCaptionContainer"] { font-family:'IBM Plex Mono',monospace; font-variant-numeric:tabular-nums; }
[data-testid="stImage"] img { border:1.5px solid #D6D3D1; border-radius:4px; }
</style>
<div class="lab-kicker">NASA graphic standards · Braun instrument logic · Developmental science</div>
<h1>Multimodal Behavioral Coding<br>&amp; Egocentric Attention Workbench</h1>
<p class="lab-subtitle">An instrument for inspecting visual dominance, candidate reaches, and word–referent alignment in tabletop learning episodes.</p>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_scene_sequence():
    return synthetic_scene_sequence(60)


@st.cache_data(show_spinner=False)
def cached_learning_curve():
    return simulate_vocabulary_acquisition(naming_trials=20, simulations=300)

if ui is not None and hasattr(ui, "metric_card"):
    def show_metric(label: str, value: str, detail: str, key: str) -> None:
        ui.metric_card(label=label, value=value, description=detail, key=key)
else:
    def show_metric(label: str, value: str, detail: str, key: str) -> None:
        st.metric(label, value, help=detail)

mode = st.radio("Choose a session", ["Synthetic embodied word-learning session", "Upload tabletop video", "Live Webcam Dominance Test"],
                horizontal=True, key="session_mode")
data = None
preview_bytes = None
if mode.startswith("Synthetic"):
    with st.sidebar:
        st.header("Session parameters")
        duration = st.slider("Coded duration (seconds)", 15, 120, 60, 15, key="demo_duration")
        seed = st.number_input("Random seed", min_value=0, value=27, step=1, key="demo_seed")
        sample_hz = st.select_slider("Coding sample rate (Hz)", options=[2, 5, 10, 15], value=10, key="demo_rate")
    data = demo_data(duration_sec=float(duration), sample_hz=float(sample_hz), seed=int(seed))
    st.caption("Generated observations are a teaching illustration, not data from children or families.")
elif mode == "Upload tabletop video":
    st.sidebar.header("Video session")
    uploaded = st.file_uploader("Choose an MP4 or MOV clip", type=["mp4", "mov"], key="video_upload")
    sample_hz = st.sidebar.select_slider("Video sampling rate (Hz)", options=[2, 5, 10, 15], value=10, key="video_rate")
    speech_file = st.sidebar.file_uploader("Optional timestamped word labels", type=["csv"], key="speech_upload",
                                            help="CSV columns: timestamp_sec, spoken_word")
    if uploaded:
        try:
            speech = pd.read_csv(speech_file) if speech_file else None
            with st.spinner("Sampling frames and detecting color and motion regions…"):
                with tempfile.TemporaryDirectory() as tempdir:
                    video_path = Path(tempdir) / Path(uploaded.name).name
                    video_path.write_bytes(uploaded.getvalue())
                    preview_path = Path(tempdir) / "annotated_demo.mp4"
                    data = video_data(str(video_path), float(sample_hz), str(preview_path), speech)
                    preview_bytes = preview_path.read_bytes() if preview_path.exists() else None
        except (ValueError, OSError, KeyError) as exc:
            st.error(f"Video coding failed: {exc}")
    else:
        st.info("Upload a clip to generate frame-level codes. The detector returns reviewable color-region and motion candidates.")
else:
    st.info("Capture one tabletop view to inspect candidate region area. The camera still is analyzed locally in this session.")

st.divider()
st.markdown('<div class="section-index">01 // FRAME SCRUBBER</div>', unsafe_allow_html=True)
scene_frames, scene_data = cached_scene_sequence()
scrub_col, frame_col = st.columns([1, 2.1], gap="large")
with scrub_col:
    frame_index = st.slider("Frame scrubber", 0, 59, 0, key="scene_frame",
                            help="Scrub through the 60-frame synthetic scene.")
    frame_row = scene_data.iloc[frame_index]
    active_tiers = sum(bool(value) and str(value).lower() not in {"none", "nan"}
                       for value in (frame_row.gaze_target, frame_row.hand_reach, frame_row.spoken_word))
    st.markdown(f'<div class="frame-readout">FRAME {frame_index + 1:02d} / 60 · {active_tiers}/3 TIERS ACTIVE</div>',
                unsafe_allow_html=True)
    st.caption(f"{frame_row.gaze_target.upper()} · VISUAL DOMINANCE {frame_row.target_area_pct:.1f}% · 2 DISTRACTORS")
    st.caption("Blue: high-dominance frame · Grey: lower-dominance frame · Graphite vector: reach")
with frame_col:
    st.image(scene_frames[frame_index][:, :, ::-1], width="stretch",
             caption="Synthetic annotated view — objects, gaze, reach, and bounding boxes are generated for demonstration.")

if data is not None:
    events = event_log(data, float(sample_hz))
    mapping = mapping_comparison(data)
    words = data.spoken_word.fillna("").astype(str).str.strip()
    has_word = words.ne("") & ~words.str.lower().isin(["nan", "none"])
    aligned_rate = float(data.loc[has_word, "is_aligned"].astype(bool).mean() * 100) if has_word.any() else 0.0
    high_rate = float((data.target_area_pct >= 50).mean() * 100)
    lift_label = f"{mapping['lift_pct']:+.1f} pp" if pd.notna(mapping["lift_pct"]) else "Not estimable"
    st.markdown('<div class="section-index">SESSION SUMMARY</div>', unsafe_allow_html=True)
    with st.container(key="kpi-row"):
        metrics = st.columns(4, gap="small")
        metric_data = [("Total Coded Frames", f"{len(data):,}", "Frame-sampled observations"),
                       ("Joint-Attention Alignment", f"{aligned_rate:.1f}%" if has_word.any() else "N/A", "Among timestamped word samples"),
                       ("High-Dominance Gaze", f"{high_rate:.1f}%", "Frames with target area ≥ 50%"),
                       ("Embodied Word-Mapping Lift", lift_label, "High dominance minus cluttered scenes")]
        for column, (label, value, detail) in zip(metrics, metric_data):
            with column:
                show_metric(label, value, detail, f"session_metric_{label.lower().replace(' ', '_')}")

    st.markdown('<div class="section-index">02 // MULTIMODAL TIMELINE</div>', unsafe_allow_html=True)
    timeline = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.14,
                             row_heights=[.56, .44],
                             subplot_titles=("VISUAL DOMINANCE · FRAME AREA", "GAZE STATE AND BEHAVIORAL EVENTS"))
    high_scene = data.target_area_pct >= 50
    low_scene = ~high_scene
    timeline.add_trace(go.Scatter(x=data.timestamp_sec, y=data.target_area_pct.where(low_scene),
                                  name="Cluttered / <50%", mode="markers+lines",
                                  line=dict(color="#78716C", width=1.5), marker=dict(color="#78716C", size=4),
                                  connectgaps=False), row=1, col=1)
    timeline.add_trace(go.Scatter(x=data.timestamp_sec, y=data.target_area_pct.where(high_scene),
                                  name="High dominance / ≥50%", mode="markers+lines",
                                  line=dict(color="#0369A1", width=2), marker=dict(color="#0369A1", size=5),
                                  connectgaps=False), row=1, col=1)
    timeline.add_hline(y=50, line_dash="dash", line_color="#78716C", opacity=.8, row=1, col=1)
    target_codes, target_names = pd.factorize(data.gaze_target)
    timeline.add_trace(go.Scatter(x=data.timestamp_sec, y=target_codes, name="Gaze target",
                                  mode="markers+lines", line=dict(color="#18181B", shape="hv", width=1.5),
                                  marker=dict(size=4, color="#18181B"), text=data.gaze_target,
                                  hovertemplate="%{x:.2f}s · %{text}<extra>Gaze target</extra>"), row=2, col=1)
    reaches = data.hand_reach.fillna("").ne("none") & data.hand_reach.fillna("").ne("")
    n_states = len(target_names)
    reach_lane, speech_lane = n_states, n_states + 1
    timeline.add_trace(go.Scatter(x=data.loc[reaches, "timestamp_sec"], y=[reach_lane] * int(reaches.sum()),
                                  mode="markers", name="Hand reach", text=data.loc[reaches, "hand_reach"],
                                  hovertemplate="%{x:.2f}s · reach: %{text}<extra></extra>",
                                  marker=dict(symbol="triangle-up", size=9, color="#78716C")), row=2, col=1)
    speech_rows = data.loc[has_word]
    timeline.add_trace(go.Scatter(x=speech_rows.timestamp_sec, y=[speech_lane] * len(speech_rows),
                                  mode="markers+text", name="Spoken word", text=speech_rows.spoken_word,
                                  textposition="top center", hovertemplate="%{x:.2f}s · word: %{text}<extra></extra>",
                                  marker=dict(symbol="diamond", size=9, color="#EA580C")), row=2, col=1)
    session_end = float(data.timestamp_sec.max()) if len(data) else 0.0
    scrub_time_sec = (frame_index / 59) * session_end if session_end > 0 else 0.0
    active_scene_row = scene_data.iloc[frame_index]
    scrub_color = "#0369A1" if active_scene_row.target_area_pct >= 50 else "#78716C"
    timeline.add_vline(x=scrub_time_sec, line_color=scrub_color, line_width=1.5, opacity=.9,
                       annotation_text=f"Frame {frame_index + 1:02d}", annotation_position="top left",
                       row="all", col=1)
    timeline.update_layout(height=530, template="plotly_white", paper_bgcolor="#F4F3EF", plot_bgcolor="#FFFFFF",
                           margin=dict(l=45, r=35, t=112, b=48), hovermode="x unified",
                           font=dict(family="IBM Plex Mono, monospace", size=12, color="#18181B"),
                           legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0,
                                       font=dict(size=12, color="#18181B"), bgcolor="rgba(244,243,239,.8)"),
                           xaxis=dict(gridcolor="#D6D3D1", tickfont=dict(family="IBM Plex Mono")),
                           xaxis2=dict(title="TIME (SECONDS)", gridcolor="#D6D3D1", tickfont=dict(family="IBM Plex Mono")),
                           yaxis=dict(title="FRAME AREA (%)", range=[0, 100], gridcolor="#D6D3D1", tickfont=dict(family="IBM Plex Mono")),
                           yaxis2=dict(title="STATE / EVENT", range=[-.5, speech_lane + .5],
                                       tickmode="array", tickvals=list(range(n_states + 2)),
                                       ticktext=list(target_names) + ["Hand reach", "Spoken word"],
                                       gridcolor="#D6D3D1", tickfont=dict(family="IBM Plex Mono")))
    timeline.update_xaxes(tickfont=dict(size=11, color="#18181B"),
                          title_font=dict(size=12, color="#18181B"),
                          gridcolor="#E7E5E4", linecolor="#A8A29E")
    timeline.update_yaxes(tickfont=dict(size=11, color="#18181B"),
                          title_font=dict(size=12, color="#18181B"),
                          gridcolor="#E7E5E4", linecolor="#A8A29E")
    timeline.update_annotations(font=dict(family="IBM Plex Mono, monospace", size=12, color="#18181B"))
    st.plotly_chart(timeline, width="stretch", key="multimodal_timeline")
    st.caption(f"Scrubber position is shown at {scrub_time_sec:.2f} s of the session.")

    with st.expander("WORD MAPPING BY VISUAL DOMINANCE"):
        if mapping["high_n"] and mapping["clutter_n"]:
            st.write(f"High dominance: {mapping['high_accuracy']:.1%} (n={mapping['high_n']}); cluttered: {mapping['clutter_accuracy']:.1%} (n={mapping['clutter_n']}); difference {mapping['lift_pct']:+.1f} percentage points; permutation p={mapping['p_value']:.4f}.")
            st.caption("Descriptive comparison only; bootstrap intervals do not account for repeated observations within sessions.")
        else:
            st.write("Comparison needs spoken-word samples in both dominance strata.")

    st.subheader("Frame and event records")
    download_frame_col, download_event_col = st.columns(2, gap="small")
    with download_frame_col:
        st.download_button("Download Frame CSV", data.to_csv(index=False).encode(), "coding_output.csv",
                           "text/csv", key="download_frame_csv", width="stretch")
    with download_event_col:
        st.download_button("Download Datavyu Event Log", events.to_csv(index=False).encode(),
                           "behavior_events.csv", "text/csv", key="download_datavyu_event_log", width="stretch")
    with st.expander("Inspect Raw Frame & Datavyu Event Tables"):
        frame_tab, event_tab = st.tabs(["Frame-level coding", "Datavyu / ELAN event log"])
        with frame_tab:
            st.dataframe(data, width="stretch", height=320, hide_index=True)
        with event_tab:
            st.dataframe(events, width="stretch", height=320, hide_index=True)
    if preview_bytes:
        st.video(preview_bytes)
        st.download_button("Download annotated video", preview_bytes, "annotated_demo.mp4", "video/mp4", key="download_annotated_video")

if mode == "Live Webcam Dominance Test":
    st.markdown('<div class="section-index">LIVE WEBCAM DOMINANCE TEST</div>', unsafe_allow_html=True)
    if hasattr(st, "camera_input"):
        camera_image = st.camera_input("Hold an object close vs. far from your camera", key="webcam_capture")
        if camera_image is not None:
            try:
                annotated, result = analyze_webcam_image(camera_image.getvalue())
                image_col, score_col = st.columns([1.5, 1])
                with image_col:
                    st.image(annotated[:, :, ::-1], width="stretch", caption="Detected saturated region and estimated image area")
                with score_col:
                    st.metric("Word-Learning Readiness Score", f"{result['target_area_pct']:.1f}%")
                    st.write(result["status"])
                    st.caption(f"Candidate target: {result['target']} · Other color regions: {result['distractor_count']}")
                    st.caption("Heuristic scene-area index; it is not a validated readiness or learning score.")
            except ValueError as exc:
                st.error(str(exc))
    else:
        st.info("This Streamlit version does not provide camera_input; upgrade Streamlit to enable webcam capture.")

st.markdown('<div class="section-index">03 // WORD-LEARNING CURVE</div>', unsafe_allow_html=True)
st.markdown("A small computational demonstration contrasts repeated naming in scenes with a dominant referent against wider, more cluttered views.")
simulation = cached_learning_curve()
curve = go.Figure()
for condition in ["Egocentric Toddler View", "Wide-Angle Adult View"]:
    part = simulation[simulation.condition == condition]
    color = "#0369A1" if condition == "Egocentric Toddler View" else "#78716C"
    curve.add_trace(go.Scatter(x=part.trial, y=part.accuracy * 100, name=condition,
                               mode="lines+markers", line=dict(color=color, width=2.5), marker=dict(size=6),
                               error_y=dict(type="data", symmetric=False,
                                            array=(part.ci_high - part.accuracy) * 100,
                                            arrayminus=(part.accuracy - part.ci_low) * 100,
                                            visible=True, color=color, thickness=1, width=2)))
curve.update_layout(height=400, template="plotly_white", paper_bgcolor="#F4F3EF", plot_bgcolor="#FFFFFF",
                    title=dict(text="MAPPING ACCURACY BY NAMING TRIAL", x=0, y=.94,
                               font=dict(family="IBM Plex Sans", size=15, color="#18181B")),
                    font=dict(family="IBM Plex Mono, monospace", size=12, color="#18181B"),
                    margin=dict(l=45, r=20, t=104, b=45),
                    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0,
                                font=dict(size=12, color="#18181B")),
                    xaxis_title="NAMING TRIAL", yaxis_title="MAPPING ACCURACY (%)",
                    yaxis=dict(range=[0, 100], gridcolor="#D6D3D1", tickfont=dict(family="IBM Plex Mono")),
                    xaxis=dict(dtick=2, gridcolor="#D6D3D1", tickfont=dict(family="IBM Plex Mono")))
curve.update_xaxes(tickfont=dict(size=11, color="#18181B"),
                   title_font=dict(size=12, color="#18181B"),
                   gridcolor="#E7E5E4", linecolor="#A8A29E")
curve.update_yaxes(tickfont=dict(size=11, color="#18181B"),
                   title_font=dict(size=12, color="#18181B"),
                   gridcolor="#E7E5E4", linecolor="#A8A29E")
st.plotly_chart(curve, width="stretch", key="vocabulary_learning_curve")
st.caption("Toy model: dominance changes the probability that the intended referent is encoded; evidence accumulates across five labels. Error bars show simulation quantiles. This is a conceptual illustration, not a fitted child-learning model.")

st.divider()
st.markdown("<p class='lab-note'>Method note · Visual dominance estimates detected image-region area, not retinal visual angle or eye gaze. HSV color regions do not identify semantic toys. Skin/motion candidates may include other movement or miss occluded hands. Review codes against synchronized eye tracking and human speech/video annotation before research inference.</p>", unsafe_allow_html=True)
