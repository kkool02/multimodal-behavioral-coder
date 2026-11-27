# Automated Behavioral Coding Demo

This small project demonstrates a reproducible coding pipeline for child word-learning research. In these studies, researchers often annotate video frame by frame to record where a child looks, which object they reach toward, and what a caregiver says. Aligning these channels helps study attention, gesture, and early word learning. The included synthetic mode creates an end-to-end example; the video mode is a transparent OpenCV baseline, not a validated behavioral measurement system.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Generate and analyze the demo

```bash
python coder.py --demo
python analyze_coding.py
```

This creates `coding_output.csv` at 10 samples per second for 60 seconds, with columns `timestamp_sec`, `gaze_target`, `hand_reach`, `spoken_word`, and `is_aligned`. Speech labels are placed at utterance onsets. Alignment is counted when the spoken object label matches the gaze target at that timestamp.

## Analyze a video

```bash
python coder.py --video path/to/clip.mp4
python analyze_coding.py
```

The video baseline samples frames at roughly 10 Hz. It finds saturated color regions as candidate objects and frame-to-frame motion blobs in the lower image as possible hand reaches. A detected object closest to the image center is reported as `gaze_target`, which is only a visual-salience proxy; actual gaze direction requires eye tracking or human annotation. Color names are heuristic (`red_object`, `blue_object`, and so on), and the motion detector cannot reliably distinguish hands from other movement. This mode cannot infer speech, so `spoken_word` is blank and alignment metrics are unavailable unless speech labels are added by an annotator or another speech pipeline. Review and validate all codes against the original video before research use.

## Example output metrics

Running the synthetic demo produces a report with gaze duration by target, the proportion of timestamped word samples aligned with gaze, and word-object co-occurrence counts. Exact values are generated from a fixed random seed; representative values are around 16–19 seconds of classified gaze per object and roughly 75–85% alignment. Real-video results depend heavily on lighting, camera angle, object color, and movement.

The analyzer also saves a timeline plot:

![Attention Timeline](attention_timeline.png)
