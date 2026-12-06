"""Plot training curves and evaluation results from the CSVs in results/.

Writes PNGs to results/plots/. Plots whose input files don't exist yet are skipped.
Run as:

    uv run python -m powerlifting_predictor.plots
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
# Feature additions to compare: (plot name, description, results before, results after).
# Each "before" folder keeps the result CSVs from just before that change.
COMPARISONS = [
    (
        "single_lift",
        "single-lift history",
        RESULTS_DIR / "before_single_lift",
        RESULTS_DIR / "before_attempts",
    ),
    (
        "attempts",
        "attempt features",
        RESULTS_DIR / "before_attempts",
        RESULTS_DIR / "before_year_age",
    ),
    (
        "year_age",
        "calendar year and age fallback",
        RESULTS_DIR / "before_year_age",
        RESULTS_DIR / "before_clip_dedup",
    ),
    (
        "clip_dedup",
        "wider clipping and same-day rule",
        RESULTS_DIR / "before_clip_dedup",
        RESULTS_DIR / "before_data_fixes",
    ),
    (
        "data_fixes",
        "reviewer's data fixes",
        RESULTS_DIR / "before_data_fixes",
        RESULTS_DIR,
    ),
]
# Neural models and the ensemble (all have interval and hidden-input results).
NN_MODELS = [
    "nn_normal",
    "nn_studentt",
    "nn_studentt_seq",
    "nn_studentt_seq_big",
    "ensemble_nn_studentt_seq",
]
# Fixed order = fixed colour per model. lightgbm_sum (total only) = sum of the lift models.
MODELS = ["last", "lightgbm", "lightgbm_sum", *NN_MODELS]
TARGETS = ["squat", "bench", "deadlift", "total"]
SCENARIOS = ["all_inputs", "no_federation", "no_bodyweight", "only_sex_and_history"]
INTERVAL_LEVEL = 0.8

# Categorical colours in fixed order (validated reference palette, light mode).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": TEXT,
        "font.size": 9,
    }
)


def load_results(directory: Path = RESULTS_DIR) -> pd.DataFrame:
    """All evaluation tables in one frame; baselines count as the all_inputs scenario."""
    frames = []
    baselines = directory / "baselines.csv"
    if baselines.exists():
        df = pd.read_csv(baselines).rename(columns={"baseline": "model"})
        frames.append(df.assign(scenario="all_inputs"))
    for name in NN_MODELS:
        path = directory / f"{name}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def grouped_bars(ax, groups, series: dict[str, list[float]], colors, fmt, label_size=7):
    """Bars per group, one colour per series, with a 2px surface gap and value labels."""
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(
            x + (i - (len(series) - 1) / 2) * width,
            values,
            width,
            label=name,
            color=colors[i],
            edgecolor=SURFACE,
            linewidth=2,
        )
        labels = [fmt(v) if np.isfinite(v) else "" for v in values]
        ax.bar_label(bars, labels=labels, padding=2, fontsize=label_size, color=TEXT_SECONDARY)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)


def save(fig, name: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def plot_learning_curves() -> None:
    histories = {
        name: pd.read_csv(RESULTS_DIR / f"{name}_history.csv")
        for name in NN_MODELS
        if (RESULTS_DIR / f"{name}_history.csv").exists()
    }
    if not histories:
        print("  skipped learning_curves (no training history yet)")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, h in histories.items():
        color = COLORS[MODELS.index(name)]
        ax.plot(h["epoch"], h["train_nll"], color=color, lw=2, ls="--", label=f"{name} train")
        ax.plot(h["epoch"], h["val_nll"], color=color, lw=2, marker="o", ms=4, label=f"{name} val")
    ax.set(xlabel="epoch", ylabel="negative log-likelihood (lower is better)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("Learning curves", loc="left")
    ax.legend()
    save(fig, "learning_curves")


def model_legend(fig, models: list[str]) -> None:
    """One shared legend (above the panels) identifying models by colour."""
    handles = [Rectangle((0, 0), 1, 1, color=COLORS[MODELS.index(m)]) for m in models]
    fig.legend(handles, models, loc="lower left", bbox_to_anchor=(0.01, 1.0), ncol=len(models))


def plot_mae(results: pd.DataFrame) -> None:
    """MAE per target and model on test, for returning and new lifters."""
    df = results[(results.split == "test") & (results.scenario == "all_inputs")]
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(14, 6.5), sharey=False)
    for row, segment in enumerate(["returning", "new"]):
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            part = df[(df.segment == segment) & (df.target == target)].set_index("model")
            models = [m for m in MODELS if m in part.index]  # lightgbm_sum: total only
            bars = ax.bar(
                range(len(models)),
                [part.mae[m] for m in models],
                width=0.75,
                color=[COLORS[MODELS.index(m)] for m in models],
                edgecolor=SURFACE,
                linewidth=2,
            )
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7, color=TEXT_SECONDARY)
            ax.set_xticks([])  # models are identified by the shared legend
            ax.set_title(f"{target} — {segment} lifters", loc="left")
            if col == 0:
                ax.set_ylabel("MAE (kg)")
    fig.suptitle("Test MAE by model (lower is better)", x=0.01, ha="left", color=TEXT, y=1.08)
    fig.tight_layout()
    model_legend(fig, [m for m in MODELS if m in set(df.model)])
    save(fig, "mae_by_model")


def panel_grid(n: int, panel_width: float, panel_height: float):
    """Figure with n panels in rows of two; unused panels are removed."""
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(2 * panel_width, rows * panel_height), squeeze=False)
    for ax in axes.flat[n:]:
        ax.remove()
    return fig, list(axes.flat[:n])


def plot_coverage(results: pd.DataFrame) -> None:
    """Share of test results inside the 80% interval, per target and scenario."""
    if "coverage" not in results:  # only the neural models predict intervals
        print("  skipped coverage (no neural model results yet)")
        return
    df = results[(results.split == "test") & (results.segment == "all")].dropna(subset="coverage")
    models = [m for m in NN_MODELS if m in set(df.model)]
    if not models:
        print("  skipped coverage (no neural model results yet)")
        return
    fig, axes = panel_grid(len(models), 7, 3.6)
    for ax, model in zip(axes, models, strict=True):
        part = df[df.model == model].set_index(["scenario", "target"]).coverage
        series = {s: [part.get((s, t), np.nan) for t in TARGETS] for s in SCENARIOS}
        grouped_bars(ax, TARGETS, series, COLORS, lambda v: f"{v:.0%}", label_size=6)
        ax.axhline(INTERVAL_LEVEL, color=TEXT, lw=1, ls="--")
        ax.text(len(TARGETS) - 0.5, INTERVAL_LEVEL, " 80%", va="center", color=TEXT)
        ax.set(ylim=(0, 1.05), ylabel="share inside 80% interval")
        ax.set_title(model, loc="left")
    fig.suptitle("Test 80% interval coverage (target: dashed line)", x=0.01, ha="left", y=1.06)
    fig.tight_layout()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.01, 1.0),
        ncol=len(SCENARIOS),
    )
    save(fig, "interval_coverage")


def plot_hidden_inputs(results: pd.DataFrame) -> None:
    """How MAE grows when inputs are unknown, per target (test, all lifters)."""
    df = results[(results.split == "test") & (results.segment == "all")]
    models = [m for m in NN_MODELS if m in set(df.model)]
    if not models:
        print("  skipped hidden_inputs (no neural model results yet)")
        return
    fig, axes = panel_grid(len(TARGETS), 7, 3.6)
    labels = [s.replace("only_sex_and_history", "sex+history").replace("_", " ") for s in SCENARIOS]
    for ax, target in zip(axes, TARGETS, strict=True):
        part = df[df.target == target].set_index(["model", "scenario"]).mae
        series = {m: [part.get((m, s), np.nan) for s in SCENARIOS] for m in models}
        colors = [COLORS[MODELS.index(m)] for m in models]
        grouped_bars(ax, labels, series, colors, lambda v: f"{v:.1f}", label_size=6)
        ax.set(title=target, ylabel="MAE (kg)")
        ax.title.set_ha("left")
        ax.title.set_x(0)
    fig.suptitle("Test MAE with inputs hidden", x=0.01, ha="left", color=TEXT, y=1.06)
    fig.tight_layout()
    model_legend(fig, models)
    save(fig, "hidden_inputs")


def plot_improvement(name: str, label: str, before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Change in test MAE (after - before) per model, target and lifter segment."""
    keys = ["model", "target", "segment"]
    pick = lambda d: d[(d.split == "test") & (d.scenario == "all_inputs")].set_index(keys).mae  # noqa: E731
    change = (pick(after) - pick(before)).dropna()
    # Retrained models ("last" is unaffected; lightgbm_sum is total-only).
    retrained = ["lightgbm", "nn_studentt_seq", "ensemble_nn_studentt_seq"]
    models = [m for m in retrained if m in change.index.get_level_values("model")]
    if not models:
        print(f"  skipped improvement_{name} (no models with before and after results)")
        return
    segments = ["all", "returning", "new"]
    fig, axes = panel_grid(len(TARGETS), 7, 3.4)
    for ax, target in zip(axes, TARGETS, strict=True):
        series = {m: [change.get((m, target, seg), np.nan) for seg in segments] for m in models}
        colors = [COLORS[MODELS.index(m)] for m in models]
        grouped_bars(ax, [f"{s} lifters" for s in segments], series, colors, "{:+.2f}".format)
        ax.axhline(0, color=TEXT, lw=1)
        ax.set(title=target, ylabel="change in MAE (kg)")
        ax.title.set_ha("left")
        ax.title.set_x(0)
    fig.suptitle(
        f"Effect of {label}: change in test MAE (negative = better)",
        x=0.01,
        ha="left",
        color=TEXT,
        y=1.06,
    )
    fig.tight_layout()
    model_legend(fig, models)
    save(fig, f"improvement_{name}")


def main() -> None:
    print(f"Writing plots to {PLOTS_DIR} ...", flush=True)
    plot_learning_curves()
    results = load_results()
    if results.empty:
        print("  skipped result plots (no results CSVs yet)")
        return
    plot_mae(results)
    plot_coverage(results)
    plot_hidden_inputs(results)
    for name, label, before, after in COMPARISONS:
        if before.exists() and after.exists():
            plot_improvement(name, label, load_results(before), load_results(after))


if __name__ == "__main__":
    main()
