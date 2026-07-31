"""Analyze Agent96 hyperparameter evaluation results.

Reads the CSV produced by eval_hyperparams.py and generates:
  1. Ranked summary table with confidence intervals
  2. Per-scenario breakdown heatmap
  3. Per-opponent breakdown heatmap
  4. Sensitivity tornado chart (which params matter most)
  5. Score distribution boxplots
  6. Agreement rate vs score scatter
  7. Pareto front: advantage vs deception
  8. Best config recommendation

Usage:
    uv run python report/scripts/analyze_hyperparams.py
    uv run python report/scripts/analyze_hyperparams.py --input report/data/eval_results.csv --top 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = REPORT_DIR.parent
DATA_DIR = REPORT_DIR / "data"
OUTPUTS_DIR = REPORT_DIR / "outputs"

sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

# Try matplotlib with Agg backend (no display needed)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ============================================================================
# Data loading
# ============================================================================

def load_results(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Fill missing scores for no-agreement cases
    df["score"] = df["score"].fillna(0.0)
    df["advantage"] = df["advantage"].fillna(0.0)
    df["deception"] = df["deception"].fillna(0.0)
    df["agent_utility"] = df["agent_utility"].fillna(0.0)
    df["opponent_utility"] = df["opponent_utility"].fillna(0.0)
    return df


# ============================================================================
# Summary statistics
# ============================================================================

def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-config summary with mean, std, 95% CI, and sample size."""
    grouped = df.groupby("config")

    summary = grouped.agg(
        n=("score", "count"),
        agreement_rate=("agreement", "mean"),
        mean_score=("score", "mean"),
        std_score=("score", "std"),
        mean_advantage=("advantage", "mean"),
        std_advantage=("advantage", "std"),
        mean_deception=("deception", "mean"),
        std_deception=("deception", "std"),
        mean_agent_util=("agent_utility", "mean"),
        mean_opp_util=("opponent_utility", "mean"),
        mean_steps=("steps", "mean"),
        mean_elapsed=("elapsed_s", "mean"),
    )

    # 95% confidence interval for the mean score
    summary["ci95_score"] = 1.96 * summary["std_score"] / np.sqrt(summary["n"])
    summary["score_lo"] = summary["mean_score"] - summary["ci95_score"]
    summary["score_hi"] = summary["mean_score"] + summary["ci95_score"]

    return summary.sort_values("mean_score", ascending=False)


def compute_scenario_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Per-config × per-scenario mean score."""
    return df.pivot_table(
        index="config", columns="scenario", values="score",
        aggfunc="mean",
    )


def compute_opponent_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Per-config × per-opponent mean score."""
    return df.pivot_table(
        index="config", columns="opponent", values="score",
        aggfunc="mean",
    )


# ============================================================================
# Sensitivity analysis
# ============================================================================

def compute_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """For sensitivity configs (sens_*_low / sens_*_high), compute the
    delta from baseline for each parameter."""
    baseline_mask = df["config"] == "baseline"
    if baseline_mask.sum() == 0:
        return pd.DataFrame()

    baseline_score = df.loc[baseline_mask, "score"].mean()
    sens_configs = df[df["config"].str.startswith("sens_")]
    if sens_configs.empty:
        return pd.DataFrame()

    param_scores = sens_configs.groupby("config")["score"].mean()
    rows = []
    seen_params = set()
    for name, mean_score in param_scores.items():
        # Parse: sens_<param>_<low|high>
        parts = name.replace("sens_", "").rsplit("_", 1)
        if len(parts) != 2:
            continue
        param, direction = parts[0], parts[1]
        if param not in seen_params:
            seen_params.add(param)
        rows.append({
            "param": param,
            "direction": direction,
            "mean_score": mean_score,
            "delta": mean_score - baseline_score,
        })

    sensitivity = pd.DataFrame(rows)
    if sensitivity.empty:
        return sensitivity

    # Compute range (max delta - min delta) per param as importance metric
    importance = (
        sensitivity.groupby("param")
        .agg(
            low_delta=("delta", "min"),
            high_delta=("delta", "max"),
        )
    )
    importance["range"] = importance["high_delta"] - importance["low_delta"]
    importance["abs_max_delta"] = importance[["low_delta", "high_delta"]].abs().max(axis=1)
    return importance.sort_values("abs_max_delta", ascending=False)


# ============================================================================
# Visualization
# ============================================================================

COLORS = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "positive": "#059669",
    "negative": "#DC2626",
    "neutral": "#6B7280",
    "bg": "#F8FAFC",
    "grid": "#E2E8F0",
}


def style_figure(fig, ax, title: str):
    """Apply consistent styling."""
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.grid(True, alpha=0.3, color=COLORS["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_ranked_scores(summary: pd.DataFrame, top_n: int, output_dir: Path):
    """Horizontal bar chart of top N configs with CI error bars."""
    top = summary.head(top_n).iloc[::-1]  # Reverse for bottom-to-top plot

    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.35)))
    style_figure(fig, ax, f"Top {top_n} Configs by Mean Score (with 95% CI)")

    colors = [COLORS["primary"] if name != "baseline" else COLORS["secondary"] for name in top.index]
    bars = ax.barh(
        range(len(top)), top["mean_score"], xerr=top["ci95_score"],
        color=colors, edgecolor="white", linewidth=0.5,
        capsize=3, error_kw={"ecolor": COLORS["neutral"], "linewidth": 1.2},
    )

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.set_xlabel("Mean Score (Advantage + Deception)", fontsize=11)

    # Annotate values
    for i, (score, ci) in enumerate(zip(top["mean_score"], top["ci95_score"])):
        ax.text(score + ci + 0.02, i, f"{score:.3f}±{ci:.3f}",
                va="center", fontsize=8, color=COLORS["neutral"])

    fig.tight_layout()
    fig.savefig(output_dir / "01_ranked_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_heatmap(df: pd.DataFrame, summary: pd.DataFrame, top_n: int, output_dir: Path):
    """Heatmap: config × scenario."""
    scenario_df = compute_scenario_breakdown(df)
    top_configs = summary.head(top_n).index
    scenario_df = scenario_df.loc[scenario_df.index.isin(top_configs)]
    # Re-sort by overall ranking
    scenario_df = scenario_df.reindex([c for c in summary.index if c in scenario_df.index])

    fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.35)))
    style_figure(fig, ax, f"Score by Scenario (Top {top_n})")

    im = ax.imshow(scenario_df.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(scenario_df.columns)))
    ax.set_xticklabels(scenario_df.columns, fontsize=10)
    ax.set_yticks(range(len(scenario_df.index)))
    ax.set_yticklabels(scenario_df.index, fontsize=9)

    # Annotate cells
    for i in range(len(scenario_df.index)):
        for j in range(len(scenario_df.columns)):
            val = scenario_df.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if val < scenario_df.values.mean() else "black")

    fig.colorbar(im, ax=ax, label="Mean Score", shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "02_scenario_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_opponent_heatmap(df: pd.DataFrame, summary: pd.DataFrame, top_n: int, output_dir: Path):
    """Heatmap: config × opponent."""
    opponent_df = compute_opponent_breakdown(df)
    top_configs = summary.head(top_n).index
    opponent_df = opponent_df.loc[opponent_df.index.isin(top_configs)]
    opponent_df = opponent_df.reindex([c for c in summary.index if c in opponent_df.index])

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.35)))
    style_figure(fig, ax, f"Score by Opponent (Top {top_n})")

    im = ax.imshow(opponent_df.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(opponent_df.columns)))
    ax.set_xticklabels([c[:20] for c in opponent_df.columns], fontsize=9, rotation=25, ha="right")
    ax.set_yticks(range(len(opponent_df.index)))
    ax.set_yticklabels(opponent_df.index, fontsize=9)

    for i in range(len(opponent_df.index)):
        for j in range(len(opponent_df.columns)):
            val = opponent_df.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if val < opponent_df.values.mean() else "black")

    fig.colorbar(im, ax=ax, label="Mean Score", shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_dir / "03_opponent_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_tornado(sensitivity: pd.DataFrame, output_dir: Path):
    """Tornado chart: which parameters have the most impact on score."""
    if sensitivity.empty:
        return

    top = sensitivity.head(15)

    fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.4)))
    style_figure(fig, ax, "Hyperparameter Sensitivity (Impact on Score)")

    y_pos = range(len(top))
    # Plot low_delta and high_delta as diverging bars
    ax.barh(y_pos, top["low_delta"], color=COLORS["negative"], alpha=0.7, label="Low end", height=0.4, align="edge")
    ax.barh([y + 0.4 for y in y_pos], top["high_delta"], color=COLORS["positive"], alpha=0.7, label="High end", height=0.4, align="edge")
    ax.axvline(x=0, color=COLORS["neutral"], linewidth=1, linestyle="--")

    ax.set_yticks([y + 0.2 for y in y_pos])
    ax.set_yticklabels(top.index, fontsize=9)
    ax.set_xlabel("Δ Score from Baseline", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_dir / "04_sensitivity_tornado.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_score_boxplots(df: pd.DataFrame, summary: pd.DataFrame, top_n: int, output_dir: Path):
    """Boxplots showing score distribution for top configs."""
    top_configs = list(summary.head(top_n).index)
    filtered = df[df["config"].isin(top_configs)]

    fig, ax = plt.subplots(figsize=(14, 6))
    style_figure(fig, ax, f"Score Distribution (Top {top_n})")

    data_list = [filtered[filtered["config"] == c]["score"].dropna().values for c in top_configs]
    bp = ax.boxplot(
        data_list, patch_artist=True,
        boxprops=dict(facecolor=COLORS["primary"], alpha=0.6),
        medianprops=dict(color=COLORS["secondary"], linewidth=2),
        whiskerprops=dict(color=COLORS["neutral"]),
        capprops=dict(color=COLORS["neutral"]),
    )

    ax.set_xticklabels(top_configs, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Score", fontsize=11)

    fig.tight_layout()
    fig.savefig(output_dir / "05_score_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_agreement_vs_score(summary: pd.DataFrame, output_dir: Path):
    """Scatter: agreement rate vs mean score."""
    fig, ax = plt.subplots(figsize=(10, 7))
    style_figure(fig, ax, "Agreement Rate vs Mean Score")

    is_baseline = summary.index == "baseline"
    colors = [COLORS["secondary"] if b else COLORS["primary"] for b in is_baseline]
    sizes = [120 if b else 50 for b in is_baseline]

    ax.scatter(
        summary["agreement_rate"], summary["mean_score"],
        c=colors, s=sizes, alpha=0.7, edgecolors="white", linewidth=0.5,
    )

    # Label top 5 and baseline
    labeled = set()
    for name in list(summary.head(5).index) + ["baseline"]:
        if name in summary.index and name not in labeled:
            row = summary.loc[name]
            ax.annotate(
                name, (row["agreement_rate"], row["mean_score"]),
                fontsize=8, ha="left", va="bottom",
                xytext=(5, 5), textcoords="offset points",
            )
            labeled.add(name)

    ax.set_xlabel("Agreement Rate", fontsize=11)
    ax.set_ylabel("Mean Score", fontsize=11)

    fig.tight_layout()
    fig.savefig(output_dir / "06_agreement_vs_score.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_front(summary: pd.DataFrame, output_dir: Path):
    """Pareto front: mean advantage vs mean deception."""
    fig, ax = plt.subplots(figsize=(10, 7))
    style_figure(fig, ax, "Pareto Front: Advantage vs Deception")

    is_baseline = summary.index == "baseline"
    colors = [COLORS["secondary"] if b else COLORS["primary"] for b in is_baseline]
    sizes = [120 if b else 50 for b in is_baseline]

    ax.scatter(
        summary["mean_advantage"], summary["mean_deception"],
        c=colors, s=sizes, alpha=0.7, edgecolors="white", linewidth=0.5,
    )

    # Mark Pareto-optimal points
    adv = summary["mean_advantage"].values
    dec = summary["mean_deception"].values
    pareto_mask = np.ones(len(adv), dtype=bool)
    for i in range(len(adv)):
        for j in range(len(adv)):
            if i != j and adv[j] >= adv[i] and dec[j] >= dec[i] and (adv[j] > adv[i] or dec[j] > dec[i]):
                pareto_mask[i] = False
                break

    pareto_names = summary.index[pareto_mask]
    for name in pareto_names:
        row = summary.loc[name]
        ax.annotate(
            name, (row["mean_advantage"], row["mean_deception"]),
            fontsize=8, fontweight="bold", ha="left", va="bottom",
            xytext=(5, 5), textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color=COLORS["neutral"], lw=0.5),
        )

    ax.set_xlabel("Mean Advantage", fontsize=11)
    ax.set_ylabel("Mean Deception", fontsize=11)

    fig.tight_layout()
    fig.savefig(output_dir / "07_pareto_front.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(df: pd.DataFrame, summary: pd.DataFrame, top_n: int, output_dir: Path):
    """Multi-metric bar chart for top configs."""
    top_configs = list(summary.head(top_n).index)
    top_summary = summary.loc[top_configs]

    metrics = ["mean_score", "mean_advantage", "mean_deception", "agreement_rate"]
    labels = ["Score", "Advantage", "Deception", "Agreement"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor(COLORS["bg"])
    fig.suptitle(f"Multi-Metric Comparison (Top {top_n})", fontsize=14, fontweight="bold")

    for ax, metric, label in zip(axes.ravel(), metrics, labels):
        ax.set_facecolor(COLORS["bg"])
        values = top_summary[metric].values
        colors_list = [COLORS["secondary"] if c == "baseline" else COLORS["primary"] for c in top_configs]
        ax.barh(range(len(top_configs)), values, color=colors_list, alpha=0.8)
        ax.set_yticks(range(len(top_configs)))
        ax.set_yticklabels(top_configs, fontsize=8)
        ax.set_xlabel(label, fontsize=10)
        ax.grid(True, alpha=0.3, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, v in enumerate(values):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(output_dir / "08_multi_metric.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# Text report
# ============================================================================

def print_report(summary: pd.DataFrame, sensitivity: pd.DataFrame, df: pd.DataFrame, top_n: int):
    """Print a detailed text report to stdout."""
    print("\n" + "=" * 80)
    print("  AGENT96 HYPERPARAMETER EVALUATION REPORT")
    print("=" * 80)

    print(f"\n  Total configs evaluated: {len(summary)}")
    print(f"  Total negotiation runs:  {len(df)}")
    n_seeds = df["seed"].nunique()
    print(f"  Seeds per config:        {n_seeds}")
    print(f"  Scenarios:               {sorted(df['scenario'].unique())}")
    print(f"  Opponents:               {sorted(df['opponent'].unique())}")

    # Top configs
    print(f"\n{'─'*80}")
    print(f"  TOP {top_n} CONFIGS (ranked by mean score = advantage + deception)")
    print(f"{'─'*80}")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 150)
    pd.set_option("display.float_format", "{:.4f}".format)

    display_cols = ["n", "agreement_rate", "mean_score", "ci95_score", "mean_advantage", "mean_deception", "mean_steps"]
    print(summary.head(top_n)[display_cols].to_string())

    # Baseline comparison
    if "baseline" in summary.index:
        baseline_score = summary.loc["baseline", "mean_score"]
        baseline_ci = summary.loc["baseline", "ci95_score"]
        print(f"\n  Baseline: score={baseline_score:.4f} ± {baseline_ci:.4f}")
        better = summary[summary["mean_score"] > baseline_score + baseline_ci]
        if len(better) > 0:
            print(f"  Configs significantly better than baseline (outside CI): {len(better)}")
            for name in better.index:
                delta = better.loc[name, "mean_score"] - baseline_score
                print(f"    {name:30s}  Δ={delta:+.4f}  score={better.loc[name, 'mean_score']:.4f}")
        else:
            print("  No configs significantly better than baseline (within CI).")

    # Sensitivity
    if not sensitivity.empty:
        print(f"\n{'─'*80}")
        print("  HYPERPARAMETER SENSITIVITY (top 10 most impactful)")
        print(f"{'─'*80}")
        print(sensitivity.head(10).to_string())

    # Per-scenario best
    print(f"\n{'─'*80}")
    print("  BEST CONFIG PER SCENARIO")
    print(f"{'─'*80}")
    for scenario in sorted(df["scenario"].unique()):
        scenario_df = df[df["scenario"] == scenario]
        scenario_summary = scenario_df.groupby("config")["score"].mean().sort_values(ascending=False)
        best = scenario_summary.index[0]
        print(f"  {scenario:10s} → {best:30s}  score={scenario_summary.iloc[0]:.4f}")

    # Per-opponent best
    print(f"\n{'─'*80}")
    print("  BEST CONFIG PER OPPONENT")
    print(f"{'─'*80}")
    for opponent in sorted(df["opponent"].unique()):
        opp_df = df[df["opponent"] == opponent]
        opp_summary = opp_df.groupby("config")["score"].mean().sort_values(ascending=False)
        best = opp_summary.index[0]
        print(f"  {opponent:40s} → {best:30s}  score={opp_summary.iloc[0]:.4f}")

    # Best overall
    best_name = summary.index[0]
    best_row = summary.iloc[0]
    print(f"\n{'='*80}")
    print(f"  RECOMMENDATION: {best_name}")
    print(f"    Score:      {best_row['mean_score']:.4f} ± {best_row['ci95_score']:.4f}")
    print(f"    Advantage:  {best_row['mean_advantage']:.4f}")
    print(f"    Deception:  {best_row['mean_deception']:.4f}")
    print(f"    Agreement:  {best_row['agreement_rate']:.2%}")
    print(f"    Avg steps:  {best_row['mean_steps']:.1f}")
    print("=" * 80)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analyze Agent96 hyperparameter results")
    parser.add_argument("--input", type=str, default=None, help="CSV input path")
    parser.add_argument("--top", type=int, default=15, help="Number of top configs to show/plot")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    input_path = args.input or str(DATA_DIR / "eval_results.csv")
    output_dir = OUTPUTS_DIR / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(input_path).exists():
        print(f"Error: {input_path} not found. Run eval_hyperparams.py first.")
        sys.exit(1)

    print(f"Loading results from: {input_path}")
    df = load_results(input_path)
    summary = compute_summary(df)
    sensitivity = compute_sensitivity(df)

    # Text report
    print_report(summary, sensitivity, df, args.top)

    # Plots
    if not args.no_plots:
        print(f"\nGenerating plots to: {output_dir}/")
        plot_ranked_scores(summary, args.top, output_dir)
        plot_scenario_heatmap(df, summary, args.top, output_dir)
        plot_opponent_heatmap(df, summary, args.top, output_dir)
        if not sensitivity.empty:
            plot_sensitivity_tornado(sensitivity, output_dir)
        plot_score_boxplots(df, summary, args.top, output_dir)
        plot_agreement_vs_score(summary, output_dir)
        plot_pareto_front(summary, output_dir)
        plot_metric_comparison(df, summary, min(args.top, 10), output_dir)
        print(f"  8 plots saved to {output_dir}/")

    # Save summary CSV
    summary_path = Path(input_path).parent / "eval_summary.csv"
    summary.to_csv(summary_path)
    print(f"Summary saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    main()
