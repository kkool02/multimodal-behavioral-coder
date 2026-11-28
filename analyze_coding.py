"""Metrics and a reproducible stratified word-object mapping comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from coder import COLUMNS

REQUIRED = set(COLUMNS)


def mapping_comparison(data: pd.DataFrame, iterations: int = 5000, seed: int = 41) -> dict:
    """Compare mapping accuracy in high-dominance and cluttered word samples.

    The permutation p-value tests exchangeability of observed correctness labels
    between the two dominance strata. This is descriptive and not causal evidence.
    """
    words = data.spoken_word.fillna("").astype(str).str.strip()
    eligible = words.ne("") & ~words.str.lower().isin(["nan", "none"])
    subset = data.loc[eligible].copy()
    subset["correct"] = (words.loc[eligible].to_numpy() == subset.gaze_target.astype(str).to_numpy()).astype(int)
    areas = pd.to_numeric(subset.target_area_pct, errors="coerce")
    high = subset.loc[areas >= 50, "correct"].to_numpy(dtype=int)
    clutter = subset.loc[areas < 25, "correct"].to_numpy(dtype=int)
    result = {"high_n": len(high), "clutter_n": len(clutter), "high_accuracy": np.nan,
              "clutter_accuracy": np.nan, "lift_pct": np.nan, "p_value": np.nan,
              "high_ci": (np.nan, np.nan), "clutter_ci": (np.nan, np.nan)}
    if not len(high) or not len(clutter):
        return result
    rng = np.random.default_rng(seed)
    hrate, crate = high.mean(), clutter.mean()
    hboot = rng.choice(high, (iterations, len(high)), replace=True).mean(axis=1)
    cboot = rng.choice(clutter, (iterations, len(clutter)), replace=True).mean(axis=1)
    observed = hrate - crate
    pooled = np.concatenate([high, clutter])
    perm = np.empty(iterations)
    for i in range(iterations):
        shuffled = rng.permutation(pooled)
        perm[i] = shuffled[:len(high)].mean() - shuffled[len(high):].mean()
    result.update(high_accuracy=float(hrate), clutter_accuracy=float(crate),
                  lift_pct=float(100 * observed),
                  p_value=float((1 + np.sum(np.abs(perm) >= abs(observed))) / (iterations + 1)),
                  high_ci=tuple(map(float, np.quantile(hboot, [.025, .975]))),
                  clutter_ci=tuple(map(float, np.quantile(cboot, [.025, .975]))))
    return result


def simulate_vocabulary_acquisition(naming_trials: int = 20, simulations: int = 300,
                                   seed: int = 19) -> pd.DataFrame:
    """Simulate cross-situational mappings under two visual competition regimes.

    Each naming trial pairs a spoken label with its referent plus distractors.
    Dominance controls the probability that a learner encodes the referent;
    accumulated label-object evidence determines the current map. This is a toy
    computational illustration, not a fitted or validated developmental model.
    """
    rng = np.random.default_rng(seed)
    vocab = np.arange(5)
    conditions = {"Egocentric Toddler View": {"dominance": .72, "distractors": 1},
                  "Wide-Angle Adult View": {"dominance": .28, "distractors": 4}}
    results = []
    for condition, params in conditions.items():
        accuracy = np.zeros((simulations, naming_trials), dtype=float)
        for sim in range(simulations):
            evidence = np.zeros((len(vocab), len(vocab)), dtype=float)
            for trial in range(naming_trials):
                referent = int(rng.choice(vocab))
                distractors = rng.choice(vocab[vocab != referent], size=params["distractors"], replace=False)
                candidates = np.concatenate([[referent], distractors])
                # Normalize attention mass over target and distractors using relative salience.
                weights = np.full(len(candidates), (1 - params["dominance"]) / len(distractors))
                weights[0] = params["dominance"]
                attended = int(rng.choice(candidates, p=weights / weights.sum()))
                evidence[referent, attended] += 1
                # Resolve each word to its most supported referent; ties are random.
                correct = 0
                for label in vocab:
                    row = evidence[label]
                    options = np.flatnonzero(row == row.max()) if row.sum() else np.array([], dtype=int)
                    if len(options) and int(rng.choice(options)) == label:
                        correct += 1
                accuracy[sim, trial] = correct / len(vocab)
        for trial in range(naming_trials):
            values = accuracy[:, trial]
            results.append({"condition": condition, "trial": trial + 1,
                            "accuracy": float(values.mean()),
                            "ci_low": float(np.quantile(values, .025)),
                            "ci_high": float(np.quantile(values, .975)),
                            "visual_dominance": params["dominance"],
                            "distractors": params["distractors"]})
    return pd.DataFrame(results)


def analyze(csv_path: str, plot_path: str, iterations: int = 5000) -> dict:
    data = pd.read_csv(csv_path, keep_default_na=False)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    data["timestamp_sec"] = pd.to_numeric(data.timestamp_sec, errors="raise")
    data["target_area_pct"] = pd.to_numeric(data.target_area_pct, errors="coerce")
    data["distractor_count"] = pd.to_numeric(data.distractor_count, errors="coerce")
    data["is_aligned"] = data.is_aligned.astype(str).str.lower().isin(["true", "1", "yes"])
    dt = data.timestamp_sec.sort_values().diff().median()
    if pd.isna(dt) or dt <= 0:
        dt = .1
    speech = data.spoken_word.astype(str).str.strip()
    spoken = speech.ne("") & ~speech.str.lower().isin(["nan", "none"])
    valid_gaze = ~data.gaze_target.isin(["", "away", "unclassified", "none"])
    durations = (data.loc[valid_gaze].groupby("gaze_target").size() * dt).sort_values(ascending=False)
    aligned_n = int((data.is_aligned & spoken).sum())
    alignment = aligned_n / int(spoken.sum()) if spoken.sum() else np.nan
    stats = mapping_comparison(data, iterations)

    print("MULTIMODAL BEHAVIORAL CODING SUMMARY")
    print(f"Coded frames: {len(data):,} | Approx. duration: {data.timestamp_sec.max() - data.timestamp_sec.min() + dt:.1f} s")
    print("\nGaze duration by detected target:")
    if durations.empty:
        print("  No classified targets")
    for target, seconds in durations.items():
        print(f"  {target}: {seconds:.1f} s")
    print(f"\nJoint-attention alignment: {aligned_n}/{int(spoken.sum())} word samples ({alignment:.1%})" if spoken.sum()
          else "\nJoint-attention alignment: unavailable (no word labels)")
    cooccur_mask = spoken & valid_gaze
    cooccurrence = pd.DataFrame({"spoken_word": speech[cooccur_mask],
                                 "gaze_target": data.loc[cooccur_mask, "gaze_target"]}).value_counts()
    print("\nWord-object co-occurrence (spoken label → gaze target):")
    if cooccurrence.empty:
        print("  No timestamped speech labels with classified targets")
    else:
        for (word, target), count in cooccurrence.items():
            print(f"  {word} → {target}: {count}")
    print("\nHigh-Dominance vs. Cluttered Word-Mapping Accuracy")
    if not stats["high_n"] or not stats["clutter_n"]:
        print("  Comparison unavailable: need spoken-word samples in both area strata.")
    else:
        print(f"  High dominance (>=50%; n={stats['high_n']}): {stats['high_accuracy']:.1%} "
              f"(bootstrap 95% CI {stats['high_ci'][0]:.1%}–{stats['high_ci'][1]:.1%})")
        print(f"  Cluttered (<25%; n={stats['clutter_n']}): {stats['clutter_accuracy']:.1%} "
              f"(bootstrap 95% CI {stats['clutter_ci'][0]:.1%}–{stats['clutter_ci'][1]:.1%})")
        print(f"  Accuracy difference (high − cluttered): {stats['lift_pct']:+.1f} percentage points; "
              f"permutation p={stats['p_value']:.4f}")
    print("  Descriptive association; samples are not independent and this is not causal inference.")

    # Three synchronized tracks share the time axis.
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, facecolor="#F4F3EF",
                             gridspec_kw={"height_ratios": [1.2, 1, 1]})
    high_frame = data.target_area_pct >= 50
    axes[0].fill_between(data.timestamp_sec, 0, data.target_area_pct.fillna(0), where=~high_frame,
                         alpha=.12, color="#78716C", interpolate=True, label="Cluttered / <50%")
    axes[0].fill_between(data.timestamp_sec, 0, data.target_area_pct.fillna(0), where=high_frame,
                         alpha=.18, color="#0369A1", interpolate=True, label="High dominance / ≥50%")
    axes[0].plot(data.timestamp_sec, data.target_area_pct, color="#18181B", linewidth=.9)
    axes[0].axhline(50, color="#78716C", linestyle="--", linewidth=.8, label="Dominance threshold")
    axes[0].set_ylabel("FRAME AREA (%)")
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    gaze_codes, gaze_states = pd.factorize(data.gaze_target)
    axes[1].step(data.timestamp_sec, gaze_codes, where="post", color="#18181B")
    axes[1].set_yticks(range(len(gaze_states)), gaze_states)
    axes[1].set_ylabel("GAZE PROXY")
    reaches = data.hand_reach.ne("none") & data.hand_reach.ne("")
    axes[2].scatter(data.loc[reaches, "timestamp_sec"], data.loc[reaches, "hand_reach"],
                    marker="^", color="#78716C", label="Reach candidate")
    words = data.loc[spoken]
    for _, row in words.iterrows():
        axes[2].axvline(row.timestamp_sec, color="#EA580C", alpha=.48, linewidth=.8)
        axes[2].annotate(str(row.spoken_word), (row.timestamp_sec, .98), xycoords=("data", "axes fraction"),
                         rotation=55, fontsize=7, va="top", color="#EA580C")
    axes[2].set_ylabel("HAND REACH")
    axes[2].set_xlabel("TIME (SECONDS)")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.grid(axis="x", color="#D6D3D1", alpha=.6, linewidth=.6)
        ax.tick_params(colors="#18181B", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#D6D3D1")
    fig.suptitle("MULTIMODAL ATTENTION TIMELINE", y=1.01, color="#18181B", fontsize=13, fontweight="bold")
    fig.tight_layout()
    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved timeline plot to {Path(plot_path).resolve()}")
    return {"alignment_rate": alignment, "mapping": stats, "gaze_durations_sec": durations.to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize coded behavior and dominance-stratified mapping accuracy.")
    parser.add_argument("csv", nargs="?", default="coding_output.csv")
    parser.add_argument("--plot", default="attention_timeline.png")
    parser.add_argument("--iterations", type=int, default=5000, help="Bootstrap/permutation iterations.")
    args = parser.parse_args()
    try:
        analyze(args.csv, args.plot, args.iterations)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
