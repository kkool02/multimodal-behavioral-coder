"""Summarize behavioral coding CSV and plot a compact attention timeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED = {"timestamp_sec", "gaze_target", "hand_reach", "spoken_word", "is_aligned"}


def analyze(csv_path: str, plot_path: str) -> None:
    df = pd.read_csv(csv_path, keep_default_na=False)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    df["timestamp_sec"] = pd.to_numeric(df["timestamp_sec"], errors="raise")
    df["is_aligned"] = df["is_aligned"].astype(str).str.lower().isin(["true", "1", "yes"])

    dt = df.timestamp_sec.sort_values().diff().median()
    if pd.isna(dt) or dt <= 0:
        dt = 0.1
    valid_gaze = ~df.gaze_target.isin(["", "away", "unclassified", "none"])
    durations = (df.loc[valid_gaze].groupby("gaze_target").size() * dt).sort_values(ascending=False)
    speech = df.spoken_word.astype(str).str.strip()
    spoken = speech.ne("") & ~speech.str.lower().isin(["nan", "none"])
    align_count = int((df.is_aligned & spoken).sum())
    align_rate = align_count / int(spoken.sum()) if spoken.sum() else 0.0
    cooccur = df.loc[spoken & valid_gaze].groupby([speech[spoken & valid_gaze], df.loc[spoken & valid_gaze, "gaze_target"]]).size()
    cooccur.index.names = ["spoken_word", "gaze_target"]

    print("BEHAVIORAL CODING SUMMARY")
    print(f"Samples: {len(df):,} | Duration: {df.timestamp_sec.max() - df.timestamp_sec.min() + dt:.1f} s")
    print("\nGaze duration by object:")
    if durations.empty:
        print("  No classified gaze targets")
    else:
        for target, seconds in durations.items():
            print(f"  {target}: {seconds:.1f} s")
    print(f"\nJoint-attention alignment: {align_count}/{int(spoken.sum())} spoken-word samples ({align_rate:.1%})")
    print("Word-object co-occurrence (spoken word → gaze target):")
    if cooccur.empty:
        print("  No timestamped speech labels available")
    else:
        for (word, target), count in cooccur.items():
            print(f"  {word} → {target}: {count}")

    targets = sorted(set(df.gaze_target) | set(df.hand_reach) | set(speech[spoken]))
    targets = [x for x in targets if x and x not in {"away", "none", "unclassified", "reach_detected"}]
    ymap = {target: i for i, target in enumerate(targets)}
    fig, ax = plt.subplots(figsize=(12, max(3.5, 1.0 + 0.48 * len(targets))))
    for field, marker, color, label in [("gaze_target", ".", "#2878b5", "Gaze"), ("hand_reach", "^", "#e07a23", "Hand reach")]:
        subset = df[df[field].isin(ymap)]
        ax.scatter(subset.timestamp_sec, subset[field].map(ymap), s=13 if marker == "." else 22,
                   marker=marker, color=color, alpha=0.7, label=label)
    words = df[spoken]
    for _, row in words.iterrows():
        ax.axvline(row.timestamp_sec, color="#6a994e", alpha=0.16, linewidth=1)
        ax.annotate(str(row.spoken_word), (row.timestamp_sec, -0.55), rotation=55, fontsize=7,
                    color="#49783a", ha="left", va="top")
    ax.set_yticks(list(ymap.values()), list(ymap.keys()))
    ax.set_ylim(-1.2, max(1, len(ymap) - 0.5))
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Coded target")
    ax.set_title("Visual Attention, Hand Reach, and Timestamped Speech")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved timeline plot to {Path(plot_path).resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize coded behavior and save an attention timeline.")
    parser.add_argument("csv", nargs="?", default="coding_output.csv", help="Input coding CSV.")
    parser.add_argument("--plot", default="attention_timeline.png", help="Output plot path.")
    args = parser.parse_args()
    try:
        analyze(args.csv, args.plot)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
