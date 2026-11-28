# Multimodal Behavioral Coding & Egocentric Attention Workbench

**Live Interactive App:** [https://behavioral-coder.streamlit.app](https://behavioral-coder.streamlit.app)

An interactive methods prototype for developmental psychology and child word-learning research. Its visual system borrows the disciplined grids, technical labeling, and semantic color restraint of the 1975 NASA Graphic Standards Manual and Dieter Rams/Braun instrument design: technical paper, white surfaces, graphite text, NASA blue for high-dominance scenes, and signal orange only for spoken-word events and primary actions.

## Run the workbench

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The session selector offers synthetic data, MP4/MOV upload, and **Live Webcam Dominance Test**. The 60-frame tabletop scene remains available for scrubbing: inspect moving cup, ball, and blocks drawings with simulated gaze crosshair, reach vector, boxes, and image-area dominance. The readout reports the one-based frame number and active tiers; the timeline cursor follows the selection. Blue marks frames at or above 50% visual dominance, while muted stone marks lower-dominance scenes. Optional speech labels are CSV data with `timestamp_sec,spoken_word` columns. Webcam capture requires browser camera permission.

The session view includes frame-level and event-log tables with CSV downloads. Webcam captures are processed in memory and are not written to disk by the app. Uploaded video is staged in a temporary directory for coding and preview generation.

## Command-line coding and analysis

```bash
python coder.py --demo
python analyze_coding.py
```

For video and optional speech labels:

```bash
python coder.py --video session.mp4 --speech-labels words.csv --annotated-preview
python analyze_coding.py coding_output.csv
```

The frame output fields are `timestamp_sec`, `gaze_target`, `hand_reach`, `spoken_word`, `target_area_pct`, `distractor_count`, and `is_aligned`. `behavior_events.csv` contains onset-offset tiers in milliseconds (`onset_ms`, `offset_ms`, `tier`, `code_value`) for review and mapping to lab conventions in ELAN or Datavyu. The analyzer reports gaze-target duration, spoken-word/gaze co-occurrence, joint-attention alignment, and a high-dominance (`>=50%`) versus cluttered (`<25%`) word-mapping comparison. Bootstrap intervals and a permutation p-value are descriptive; the simple test does not account for within-child/session clustering or study design.

## Interactive learning-curve illustration

The workbench runs a reproducible 20-trial, five-word cross-situational simulation comparing an **Egocentric Toddler View** (high referent dominance, few distractors) with a **Wide-Angle Adult View** (lower dominance, more distractors). Across Monte Carlo runs, dominance changes how often the intended referent is encoded; mappings accumulate over naming trials. Error bars show simulation quantiles. This is a pedagogical toy model, not a fitted, validated, or causal account of child learning.

## Methodological limits

- Synthetic records and rendered objects are illustrative and do not represent child or family data.
- In real-video coding, HSV color regions are candidate visual regions and do not identify semantic object identity. The selected region near the frame center is a salience proxy, **not measured gaze**.
- `target_area_pct` estimates a detected region’s image area. It is not retinal visual angle, proof of attention, or a validated embodiment measure. `distractor_count` counts other detected color regions, not meaningful objects.
- The hand candidate detector combines a broad skin-color mask with motion and may flag other movement, miss occluded hands, or perform differently across skin tones, lighting, and cameras.
- Word-object matching on real clips is only interpretable after detected regions are human-reviewed and relabeled to consistent semantic identities.
- The webcam's “Word-Learning Readiness Score” is only the detected target-area percentage and a coarse `>=50%` scene label. It is **not** a participant assessment, readiness measure, or validated learning predictor.
- Validate automated codes against synchronized eye tracking, human video coding, and independent speech transcripts. Document sampling, reliability, preprocessing, and exclusions before research inference; protect consented participant media.

The interface loads IBM Plex Sans and IBM Plex Mono from Google Fonts when network access is available. Spoken-word points and their labels use signal orange; reach events remain muted graphite/stone so orange retains a single meaning. The vocabulary chart has two condition series with simulation-quantile error bars and a horizontal legend positioned above the plot area.
