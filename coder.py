"""Frame-level coding utilities for the behavioral coding workbench.

The video implementation is an explainable computer-vision baseline. Its
``gaze_target`` is a visual-region proxy, not a measurement of eye gaze.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

OUTPUT = "coding_output.csv"
COLUMNS = ["timestamp_sec", "gaze_target", "hand_reach", "spoken_word",
           "target_area_pct", "distractor_count", "is_aligned"]
EVENT_COLUMNS = ["onset_ms", "offset_ms", "tier", "code_value"]
OBJECTS = ("ball", "blocks", "cup")


def synthetic_scene_frame(frame_index: int, width: int = 960, height: int = 540) -> tuple[np.ndarray, dict]:
    """Render one annotated synthetic tabletop frame (index 0–59) in BGR format."""
    frame_index = int(np.clip(frame_index, 0, 59))
    canvas = np.full((height, width, 3), (239, 235, 226), dtype=np.uint8)
    cv2.rectangle(canvas, (20, 20), (width - 20, height - 20), (218, 211, 197), 2)
    cv2.putText(canvas, "TABLETOP  /  SYNTHETIC SESSION", (38, 55), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (74, 86, 79), 2, cv2.LINE_AA)
    phase = frame_index / 59 * 2 * np.pi
    target = OBJECTS[(frame_index // 12) % len(OBJECTS)]
    close_scale = 1.0 + 5.0 * ((frame_index % 12) / 11)
    centers = {
        "cup": (int(width * (.67 + .035 * np.sin(phase))), int(height * .48)),
        "ball": (int(width * (.31 + .045 * np.cos(phase * .8))), int(height * .58)),
        "blocks": (int(width * (.50 + .025 * np.sin(phase * 1.2))), int(height * .70)),
    }
    boxes = {}
    # Objects are drawn with simple distinctive silhouettes and their detected regions boxed.
    cx, cy = centers["cup"]
    cup_scale = close_scale if target == "cup" else .9
    cup_w, cup_h = int(72 * cup_scale), int(100 * cup_scale)
    cup_poly = np.array([[cx-cup_w//2, cy-cup_h//2], [cx+cup_w//2, cy-cup_h//2],
                         [cx+cup_w//3, cy+cup_h//2], [cx-cup_w//3, cy+cup_h//2]], np.int32)
    cv2.fillPoly(canvas, [cup_poly], (151, 166, 100), lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy-cup_h//2), (cup_w//2, 10), 0, 0, 360, (117, 137, 75), 4, cv2.LINE_AA)
    boxes["cup"] = (cx-cup_w//2-5, cy-cup_h//2-5, cup_w+10, cup_h+10)
    cx, cy = centers["ball"]
    ball_scale = close_scale if target == "ball" else .9
    radius = int(46 * ball_scale)
    cv2.circle(canvas, (cx, cy), radius, (88, 130, 206), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (radius//2, radius), 25, 0, 360, (128, 169, 229), 3, cv2.LINE_AA)
    boxes["ball"] = (cx-radius-5, cy-radius-5, radius*2+10, radius*2+10)
    cx, cy = centers["blocks"]
    block_scale = close_scale if target == "blocks" else .9
    side = int(66 * block_scale)
    cv2.rectangle(canvas, (cx-side, cy-side), (cx, cy), (190, 118, 79), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (cx+4, cy-side//2), (cx+side+4, cy+side//2), (174, 101, 63), -1, cv2.LINE_AA)
    boxes["blocks"] = (cx-side-5, cy-side-5, side*2+14, side+side+10)
    x, y, bw, bh = boxes[target]
    target_center = (x + bw // 2, y + bh // 2)
    visible_width = max(0, min(width, x + bw) - max(0, x))
    visible_height = max(0, min(height, y + bh) - max(0, y))
    dominance = 100 * visible_width * visible_height / (width * height)
    target_color = (161, 105, 3) if dominance >= 50 else (108, 113, 120)  # BGR: NASA blue / muted stone
    gaze = target_center
    # Eye/gaze cue and reach vector are distinct signals, both explicitly synthetic.
    cv2.circle(canvas, gaze, 17, target_color, 2, cv2.LINE_AA)
    cv2.line(canvas, (gaze[0]-25, gaze[1]), (gaze[0]+25, gaze[1]), target_color, 2, cv2.LINE_AA)
    cv2.line(canvas, (gaze[0], gaze[1]-25), (gaze[0], gaze[1]+25), target_color, 2, cv2.LINE_AA)
    start = (int(width * .35), height - 55)
    cv2.arrowedLine(canvas, start, target_center, (36, 36, 36), 5, cv2.LINE_AA, tipLength=.08)
    for name, (bx, by, bww, bhh) in boxes.items():
        active = name == target
        cv2.rectangle(canvas, (bx, by), (bx+bww, by+bhh), target_color if active else (148, 145, 133), 3 if active else 1)
        label = f"{name}  {dominance:.1f}%" if active else name
        cv2.putText(canvas, label, (bx, max(76, by-10)), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    target_color if active else (90, 91, 86), 2 if active else 1, cv2.LINE_AA)
    speech_active = frame_index % 6 == 0
    if speech_active:
        cv2.putText(canvas, f'SPOKEN WORD  "{target}"', (38, height-28), cv2.FONT_HERSHEY_SIMPLEX,
                    .62, (12, 88, 234), 2, cv2.LINE_AA)  # Signal orange is reserved for speech.
    cv2.putText(canvas, f"FRAME {frame_index + 1:02d}  /  60", (width-235, 48), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (74, 86, 79), 1, cv2.LINE_AA)
    return canvas, {"frame_index": frame_index, "timestamp_sec": float(frame_index), "gaze_target": target,
                    "hand_reach": target, "spoken_word": target if speech_active else "",
                    "target_area_pct": round(dominance, 2), "distractor_count": 2,
                    "is_aligned": bool(frame_index % 6 == 0), "boxes": boxes}


def synthetic_scene_sequence(n_frames: int = 60) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Build the complete 60-key-frame visual scene used by the frame scrubber."""
    n_frames = int(np.clip(n_frames, 1, 60))
    rendered = [synthetic_scene_frame(i) for i in range(n_frames)]
    return [item[0] for item in rendered], pd.DataFrame([item[1] for item in rendered])


def demo_data(duration_sec: float = 60.0, sample_hz: float = 10.0, seed: int = 27) -> pd.DataFrame:
    """Generate synthetic coded samples with embodied and cluttered scenes."""
    rng = np.random.default_rng(seed)
    times = np.arange(0, duration_sec, 1 / sample_hz)
    rows = []
    for t in times:
        episode, phase = int(t // 6), t % 6
        target = OBJECTS[episode % len(OBJECTS)]
        embodied = (episode % 2 == 0)
        area = float(rng.uniform(52, 82) if embodied else rng.uniform(8, 24))
        distractors = int(rng.integers(0, 2) if embodied else rng.integers(3, 7))
        if phase < 0.45 or rng.random() < 0.07:
            gaze = "away"
        else:
            gaze = target if rng.random() < 0.88 else OBJECTS[(episode + 1) % len(OBJECTS)]
        reach = target if 1 <= phase < 2.6 and rng.random() < 0.78 else "none"
        word = ""
        if abs((t - 1.0) % 2.5) < 0.5 / sample_hz:
            word = OBJECTS[int(t // 6) % len(OBJECTS)]
        aligned = bool(word and word == gaze)
        rows.append((round(float(t), 4), gaze, reach, word, round(area, 2), distractors, aligned))
    return pd.DataFrame(rows, columns=COLUMNS)


def _object_regions(frame: np.ndarray) -> list[dict]:
    """Find saturated HSV regions and classify their dominant hue profile."""
    h, w = frame.shape[:2]
    scale = min(1.0, 480 / max(h, w))
    image = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Broad HSV profile masks; hue classes are intentionally descriptive, not semantic IDs.
    profiles = [("red_object", ((0, 80, 45), (12, 255, 255))),
                ("yellow_object", ((13, 70, 55), (34, 255, 255))),
                ("green_object", ((35, 55, 40), (86, 255, 255))),
                ("blue_object", ((87, 55, 40), (130, 255, 255))),
                ("purple_object", ((131, 55, 40), (169, 255, 255))),
                ("red_object", ((170, 80, 45), (179, 255, 255)))]
    regions = []
    kernel = np.ones((5, 5), np.uint8)
    for name, (lo, hi) in profiles:
        mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 0.002 * image.shape[0] * image.shape[1]:
                continue
            x, y, ww, hh = cv2.boundingRect(contour)
            regions.append({"name": name, "box": (int(x / scale), int(y / scale), int(ww / scale), int(hh / scale)),
                            "area": area / (scale * scale), "center": ((x + ww / 2) / scale, (y + hh / 2) / scale)})
    regions.sort(key=lambda region: region["area"], reverse=True)
    # Non-maximum overlap suppression avoids duplicate red hue wraparound detections.
    kept = []
    for region in regions:
        x, y, ww, hh = region["box"]
        if any(max(0, min(x + ww, a + aw) - max(x, a)) * max(0, min(y + hh, b + ah) - max(y, b)) > .5 * min(ww * hh, aw * ah)
               for prior in kept for a, b, aw, ah in [prior["box"]]):
            continue
        kept.append(region)
    return kept


def analyze_webcam_image(image_bytes: bytes) -> tuple[np.ndarray, dict]:
    """Detect the most salient saturated contour in a webcam still and annotate it."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("The camera image could not be decoded.")
    regions = _object_regions(frame)
    h, w = frame.shape[:2]
    if regions:
        center = (w / 2, h / 2)
        region = max(regions, key=lambda r: r["area"] * (1 - .25 * np.hypot((r["center"][0]-center[0])/w,
                                                                              (r["center"][1]-center[1])/h)))
        x, y, bw, bh = region["box"]
        dominance = min(100.0, 100 * region["area"] / (w * h))
        status = "High embodied dominance" if dominance >= 50 else "Cluttered / lower dominance"
        box_color = (161, 105, 3) if dominance >= 50 else (108, 113, 120)  # BGR: NASA blue / muted stone
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), box_color, 3)
        cv2.putText(frame, f"{region['name']}  |  {dominance:.1f}%", (x, max(30, y-12)),
                    cv2.FONT_HERSHEY_SIMPLEX, .9, box_color, 2, cv2.LINE_AA)
    else:
        region, dominance, status = None, 0.0, "No color region detected"
        cv2.putText(frame, "No salient color region detected", (24, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (36, 36, 36), 2, cv2.LINE_AA)
    return frame, {"target_area_pct": round(float(dominance), 2), "status": status,
                   "distractor_count": max(0, len(regions)-1), "target": region["name"] if region else "unclassified"}


def video_data(path: str, sample_hz: float = 10.0, preview_path: str | None = None,
               speech_labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Code color regions and candidate reaches; optionally annotate sampled video.

    A skin-color mask combined with temporal motion highlights moving lower-frame
    regions. It can confuse hands with skin-like objects or background motion.
    ``speech_labels`` may contain ``timestamp_sec`` and ``spoken_word`` columns.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    stride = max(1, int(round(fps / sample_hz)))
    writer = None
    previous_gray = None
    frame_index, rows = 0, []
    if preview_path:
        Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % stride:
            frame_index += 1
            continue
        h, w = frame.shape[:2]
        timestamp = frame_index / fps
        regions = _object_regions(frame)
        # Largest detected region nearest the image center serves as a salience proxy.
        if regions:
            center = (w / 2, h / 2)
            chosen = min(regions, key=lambda r: ((r["center"][0] - center[0]) ** 2 +
                                                  (r["center"][1] - center[1]) ** 2) / max(r["area"], 1))
            gaze, area_pct = chosen["name"], min(100.0, 100 * chosen["area"] / (w * h))
        else:
            chosen, gaze, area_pct = None, "unclassified", 0.0
        small = cv2.resize(frame, (max(1, w // 4), max(1, h // 4)))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        skin = cv2.inRange(hsv, np.array([0, 28, 60], np.uint8), np.array([25, 180, 255], np.uint8))
        skin |= cv2.inRange(hsv, np.array([160, 28, 60], np.uint8), np.array([179, 180, 255], np.uint8))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        moving = np.zeros_like(gray)
        if previous_gray is not None:
            diff = cv2.absdiff(gray, previous_gray)
            _, moving = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        previous_gray = gray
        skin_motion = cv2.bitwise_and(skin, moving)
        skin_motion = cv2.morphologyEx(skin_motion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(skin_motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lower_hand = [c for c in contours if cv2.contourArea(c) > 12 and cv2.boundingRect(c)[1] > small.shape[0] * .25]
        hand = "none"
        hand_box = None
        if lower_hand:
            c = max(lower_hand, key=cv2.contourArea)
            x, y, ww, hh = cv2.boundingRect(c)
            hand_box = (x * 4, y * 4, ww * 4, hh * 4)
            if regions:
                hx, hy = (x + ww / 2) * 4, (y + hh / 2) * 4
                nearest = min(regions, key=lambda r: (r["center"][0] - hx) ** 2 + (r["center"][1] - hy) ** 2)
                hand = nearest["name"]
            else:
                hand = "reach_detected"
        word = ""
        if speech_labels is not None and not speech_labels.empty:
            nearest_label = speech_labels.iloc[(speech_labels.timestamp_sec - timestamp).abs().argmin()]
            if abs(float(nearest_label.timestamp_sec) - timestamp) <= .5 / sample_hz:
                word = str(nearest_label.spoken_word)
        aligned = bool(word and word == gaze)
        rows.append((timestamp, gaze, hand, word, round(area_pct, 3), max(0, len(regions) - (1 if chosen else 0)), aligned))
        if preview_path:
            if writer is None:
                writer = cv2.VideoWriter(preview_path, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / stride), (w, h))
                if not writer.isOpened():
                    cap.release()
                    raise ValueError(f"Could not create preview video: {preview_path}")
            annotated = frame.copy()
            for region in regions:
                x, y, ww, hh = region["box"]
                color = ((161, 105, 3) if area_pct >= 50 else (108, 113, 120)) if region is chosen else (148, 145, 133)
                cv2.rectangle(annotated, (x, y), (x + ww, y + hh), color, 2)
                cv2.putText(annotated, region["name"], (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
            if hand_box:
                x, y, ww, hh = hand_box
                cv2.rectangle(annotated, (x, y), (x + ww, y + hh), (34, 197, 94), 2)
            cv2.putText(annotated, f"Dominance {area_pct:.1f}% | Target {gaze} | Reach {hand}", (16, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (241, 245, 249), 2)
            if word:
                cv2.putText(annotated, f'SPOKEN WORD  "{word}"', (16, 62), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (12, 88, 234), 2, cv2.LINE_AA)
            writer.write(annotated)
        frame_index += 1
    cap.release()
    if writer is not None:
        writer.release()
    if not rows:
        raise ValueError("No frames could be read from video.")
    return pd.DataFrame(rows, columns=COLUMNS)


def event_log(data: pd.DataFrame, sample_hz: float | None = None) -> pd.DataFrame:
    """Convert coded frame states into onset-offset tier events (milliseconds)."""
    if data.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    dt = (1 / sample_hz) if sample_hz else float(data.timestamp_sec.diff().median())
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.1
    events = []
    tiers = {"gaze_target": "Gaze Target", "hand_reach": "Hand Reach", "spoken_word": "Spoken Word"}
    for column, tier in tiers.items():
        active = data[column].fillna("").astype(str).to_numpy()
        timestamps = data.timestamp_sec.to_numpy(dtype=float)
        start = 0
        for i in range(1, len(data) + 1):
            if i == len(data) or active[i] != active[start]:
                value = active[start]
                if value and value not in {"none", "away", "unclassified"}:
                    events.append((round(timestamps[start] * 1000), round((timestamps[i - 1] + dt) * 1000), tier, value))
                start = i
    return pd.DataFrame(events, columns=EVENT_COLUMNS).sort_values(["onset_ms", "tier"], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Code synthetic or video-based behavioral observations.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Generate a 60-second synthetic session.")
    mode.add_argument("--video", metavar="PATH", help="Code a real video with OpenCV heuristics.")
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--events", default="behavior_events.csv", help="Datavyu / ELAN event CSV path.")
    parser.add_argument("--annotated-preview", nargs="?", const="annotated_demo.mp4", help="Write annotated MP4 preview (video mode).")
    parser.add_argument("--speech-labels", help="Optional CSV with timestamp_sec, spoken_word columns.")
    args = parser.parse_args()
    try:
        if args.demo:
            data = demo_data()
        else:
            speech = pd.read_csv(args.speech_labels) if args.speech_labels else None
            data = video_data(args.video, preview_path=args.annotated_preview, speech_labels=speech)
        data.to_csv(args.output, index=False)
        event_log(data).to_csv(args.events, index=False)
        print(f"Wrote {len(data)} frames to {Path(args.output).resolve()}")
        print(f"Wrote onset-offset events to {Path(args.events).resolve()}")
        if args.annotated_preview:
            print(f"Wrote annotated preview to {Path(args.annotated_preview).resolve()}")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
