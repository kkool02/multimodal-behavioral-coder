"""Synthetic behavioral coding and a lightweight OpenCV video baseline."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


OUTPUT = "coding_output.csv"
COLUMNS = ["timestamp_sec", "gaze_target", "hand_reach", "spoken_word", "is_aligned"]
OBJECTS = ("ball", "blocks", "cup")


def demo_data() -> pd.DataFrame:
    """Create 60 s of 10 Hz synthetic gaze, reach, and timestamped speech codes."""
    rng = np.random.default_rng(27)
    times = np.round(np.arange(0, 60, 0.1), 1)
    gaze = []
    hand = []
    speech = np.full(len(times), "", dtype=object)

    # Repeated short play episodes create plausible bouts and occasional shifts.
    for i, t in enumerate(times):
        episode = int(t // 6)
        target = OBJECTS[episode % len(OBJECTS)]
        phase = t % 6
        if phase < 0.45 or rng.random() < 0.07:
            gaze.append("away")
        else:
            gaze.append(target if rng.random() < 0.88 else OBJECTS[(episode + 1) % len(OBJECTS)])
        hand.append(target if 1.0 <= phase < 2.6 and rng.random() < 0.78 else "none")

    # Each utterance is a brief word label at its onset, aligned to the referred object.
    for onset in np.arange(1.0, 60, 2.5):
        idx = int(round(onset * 10))
        word = OBJECTS[int(onset // 6) % len(OBJECTS)]
        speech[idx] = word

    aligned = [bool(w and w == g) for w, g in zip(speech, gaze)]
    return pd.DataFrame({
        "timestamp_sec": times,
        "gaze_target": gaze,
        "hand_reach": hand,
        "spoken_word": speech,
        "is_aligned": aligned,
    }, columns=COLUMNS)


def video_data(path: str, sample_hz: float = 10.0) -> pd.DataFrame:
    """Extract coarse motion/object-region codes from video using OpenCV only.

    Moving blobs in the lower image are treated as hand/reach candidates. Saturated
    color components are treated as object regions. Gaze is a salience proxy: the
    detected object nearest the frame center. This is not eye tracking.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = frame_count / fps if frame_count else 0
    if duration <= 0:
        cap.release()
        raise ValueError("Video has no readable frames or duration metadata.")

    rows = []
    previous = None
    stride = max(1, int(round(fps / sample_hz)))
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % stride:
            frame_i += 1
            continue
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, 240))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Find sufficiently large saturated components and assign stable-ish color names.
        sat = cv2.inRange(hsv, np.array([0, 65, 45]), np.array([179, 255, 255]))
        sat = cv2.morphologyEx(sat, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(sat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 180 or area > 26000:
                continue
            x, y, ww, hh = cv2.boundingRect(contour)
            roi = hsv[y:y + hh, x:x + ww]
            hue = float(np.median(roi[:, :, 0])) if roi.size else 0
            name = "red_object" if hue < 10 or hue > 170 else "yellow_object" if hue < 35 else "green_object" if hue < 85 else "blue_object" if hue < 135 else "purple_object"
            cx, cy = x + ww / 2, y + hh / 2
            candidates.append((area, name, cx, cy))

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        reach = "none"
        if previous is not None:
            diff = cv2.absdiff(gray, previous)
            _, motion = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mcontours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            lower = [c for c in mcontours if cv2.contourArea(c) > 130 and cv2.boundingRect(c)[1] > 105]
            if lower:
                mx, my, mw, mh = cv2.boundingRect(max(lower, key=cv2.contourArea))
                hand_x, hand_y = mx + mw / 2, my + mh / 2
                if candidates:
                    nearest = min(candidates, key=lambda o: (o[2] - hand_x) ** 2 + (o[3] - hand_y) ** 2)
                    reach = nearest[1]
                else:
                    reach = "reach_detected"
        previous = gray
        if candidates:
            cx0, cy0 = 160, 120
            obj = min(candidates, key=lambda o: (o[2] - cx0) ** 2 + (o[3] - cy0) ** 2)
            gaze = obj[1]
        else:
            gaze = "unclassified"
        timestamp = frame_i / fps
        rows.append((timestamp, gaze, reach, "", False))
        frame_i += 1
    cap.release()
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Code synthetic or video-based behavioral observations.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Generate a 60-second synthetic dataset.")
    mode.add_argument("--video", metavar="PATH", help="Analyze a video with OpenCV motion/color heuristics.")
    parser.add_argument("--output", default=OUTPUT, help=f"CSV output path (default: {OUTPUT}).")
    args = parser.parse_args()
    try:
        df = demo_data() if args.demo else video_data(args.video)
        df.to_csv(args.output, index=False)
        print(f"Wrote {len(df)} coded samples to {Path(args.output).resolve()}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
