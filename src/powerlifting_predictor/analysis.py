"""Analyse the sequence model's joint lift predictions on the test split.

Uses test rows with all inputs known and all three lifts known. Four figures in
results/plots/analysis_*.png and the key numbers in results/analysis_summary.csv:

1. residual_correlation: do the lifts' surprises move together on the day?
2. good_day: does a surprising squat (or bench) predict the other lifts' surprises?
3. live_meet: total error, range width and coverage before the meet, after the squat and
   after squat and bench (conditioning the joint distribution on the known lifts).
4. experience: total error, range half-width and coverage by number of earlier meets.
5. range_levels: coverage of 50%, 80% and 95% ranges (all widened by the factor fitted for
   80%) per target and segment, before the meet and after the squat.

A standardised surprise is z = (actual - predicted mean) / predicted marginal sd (from the
uncalibrated distribution). Ranges are calibrated per lifter segment. Run as:

    uv run python -m powerlifting_predictor.analysis [--model nn_studentt_seq]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pyro.distributions import MultivariateStudentT
from tqdm import tqdm

from powerlifting_predictor.ensemble import LIFTS, load_neural
from powerlifting_predictor.features import EXAMPLES_PARQUET
from powerlifting_predictor.nn_data import hide_groups
from powerlifting_predictor.nn_model import condition, predict
from powerlifting_predictor.plots import (
    COLORS,
    GRID,
    INTERVAL_LEVEL,
    RESULTS_DIR,
    TARGETS,
    TEXT,
    TEXT_SECONDARY,
    grouped_bars,
    save,
)
from powerlifting_predictor.train import EVAL_BATCH_SIZE, PREDICTED, batches, calibrate, run_model

PAIRS = [(0, 1), (0, 2), (1, 2)]  # squat-bench, squat-deadlift, bench-deadlift
Z_CLIP = 4.0
Z_BINS = np.arange(-2.5, 2.51, 0.5)  # inner edges; outer bins are open-ended
STAGES = {"before meet": [], "after squat": [0], "after squat + bench": [0, 1]}
SEGMENTS = ["returning", "new"]
MAX_N_PREV = 10  # experience buckets 0 .. 9 and 10+
LEVELS = [0.5, 0.8, 0.95]


def marginal_sd(scale_tril: np.ndarray, df: float) -> np.ndarray:
    """Per-lift standard deviation (N x 3) of a multivariate Student-t with this scale."""
    scale = np.sqrt(np.square(scale_tril).sum(-1))
    return scale * np.sqrt(df / (df - 2))


def correlation(scale_tril: np.ndarray) -> np.ndarray:
    """Per-row correlation matrices (N x 3 x 3) implied by the Cholesky factors."""
    cov = scale_tril @ np.swapaxes(scale_tril, -1, -2)
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    return cov / (sd[:, :, None] * sd[:, None, :])


def z_bin(z: np.ndarray) -> np.ndarray:
    """Bin index of each z for the edges Z_BINS (0 = below the first edge)."""
    return np.digitize(z, Z_BINS)


def bin_centres() -> np.ndarray:
    """Representative z per bin: inner midpoints, outer bins half a step beyond the edges."""
    step = Z_BINS[1] - Z_BINS[0]
    return np.concatenate([[Z_BINS[0] - step / 2], Z_BINS[:-1] + step / 2, [Z_BINS[-1] + step / 2]])


def experience_bucket(n_prev: pd.Series) -> pd.Series:
    """Number of earlier meets, with MAX_N_PREV and more pooled into one bucket."""
    return n_prev.clip(upper=MAX_N_PREV).astype(int)


def interval_stats(truth: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, float]:
    """MAE, mean interval width and coverage of one target."""
    mean, low, high = preds["mean"], preds["low"], preds["high"]
    return {
        "mae": float(np.abs(truth - mean).mean()),
        "width": float((high - low).mean()),
        "coverage": float(((truth >= low) & (truth <= high)).mean()),
    }


def coverage(truth: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Share of rows whose actual value lies inside [low, high], per column."""
    return ((truth >= low) & (truth <= high)).mean(axis=0)


def _arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {k: frame[k].to_numpy() for k in ("mean", "low", "high")}


@torch.no_grad()
def distribution_params(loaded, rows: np.ndarray, device):
    """Per-row loc (N x 3), scale_tril (N x 3 x 3) and the shared df, all inputs known."""
    model, data, history, args = loaded
    model.eval()
    hide = lambda t: hide_groups(t, [])  # noqa: E731
    locs, trils, df = [], [], np.nan
    for idx in tqdm(batches(torch.tensor(rows), EVAL_BATCH_SIZE, False), desc="Predicting"):
        dist, _ = run_model(model, data, idx, history, args, device, hide)
        locs.append(dist.loc.cpu())
        trils.append(dist.scale_tril.cpu())
        df = float(dist.df.flatten()[0])
    return torch.cat(locs), torch.cat(trils), df


def plot_residual_correlation(z: np.ndarray, rho_model: np.ndarray, summary: list) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (i, j) in zip(axes, PAIRS, strict=True):
        empirical = float(np.corrcoef(z[:, i], z[:, j])[0, 1])
        model = float(rho_model[:, i, j].mean())
        pair = f"{LIFTS[i]}-{LIFTS[j]}"
        summary += [
            ("residual_correlation", pair, "empirical", empirical),
            ("residual_correlation", pair, "model", model),
        ]
        clipped = np.clip(z[:, [i, j]], -Z_CLIP, Z_CLIP)
        ax.hexbin(*clipped.T, gridsize=40, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        ax.set(xlim=(-Z_CLIP, Z_CLIP), ylim=(-Z_CLIP, Z_CLIP), aspect="equal")
        ax.set(xlabel=f"{LIFTS[i]} surprise z", ylabel=f"{LIFTS[j]} surprise z")
        ax.grid(False)
        ax.axhline(0, color=GRID, lw=1)
        ax.axvline(0, color=GRID, lw=1)
        ax.set_title(pair, loc="left")
        ax.text(
            0.03,
            0.97,
            f"empirical r = {empirical:.2f}\nmodel r = {model:.2f}",
            transform=ax.transAxes,
            va="top",
            color=TEXT,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
    fig.suptitle(
        "Do lifts move together on the day? Standardised surprises, test "
        f"(clipped to ±{Z_CLIP:.0f}, log colour scale)",
        x=0.01,
        ha="left",
        color=TEXT,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, "analysis_residual_correlation")


def plot_good_day(z: np.ndarray, shift: dict, summary: list) -> None:
    """Mean surprise of the other lifts per bin of the known lift's surprise, vs. the model."""
    centres = bin_centres()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, known in zip(axes, [0, 1], strict=True):
        bins = z_bin(z[:, known])
        others = [k for k in range(3) if k != known]
        for color, other in zip(COLORS, others, strict=False):
            frame = pd.DataFrame({"bin": bins, "z": z[:, other], "model": shift[known][:, other]})
            means = frame.groupby("bin").mean().reindex(range(len(centres)))
            label = LIFTS[other]
            ax.plot(centres, means.z, color=color, lw=2, marker="o", ms=6, label=f"{label} actual")
            ax.plot(centres, means.model, color=color, lw=2, ls="--", label=f"{label} model")
            slope = float(np.polyfit(z[:, known], z[:, other], 1)[0])
            model_slope = float(np.polyfit(z[:, known], shift[known][:, other], 1)[0])
            pair = f"{LIFTS[known]}->{label}"
            summary += [
                ("good_day", pair, "slope_empirical", slope),
                ("good_day", pair, "slope_model", model_slope),
            ]
        ax.axhline(0, color=TEXT, lw=1)
        ax.set(xlabel=f"{LIFTS[known]} surprise z (binned)", ylabel="mean surprise z of other lift")
        ax.set_title(f"Known: {LIFTS[known]}", loc="left")
        ax.legend(loc="upper left")
    fig.suptitle(
        "Can one lift tell a good day? Solid: actual mean surprise; dashed: model's "
        "conditional shift",
        x=0.01,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout()
    save(fig, "analysis_good_day")


def plot_live_meet(live: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    stages = list(STAGES)
    labels = [s.replace("after ", "after\n") for s in stages]
    panels = [
        ("mae", "MAE of total (kg)", "{:.1f}".format),
        ("width", "mean 80% range width of total (kg)", "{:.0f}".format),
        ("coverage", "share of totals inside 80% range", "{:.0%}".format),
    ]
    for ax, (metric, title, fmt) in zip(axes, panels, strict=True):
        series = {
            f"{seg} lifters": [r[metric] for s in stages for r in live if r["group"] == (seg, s)]
            for seg in SEGMENTS
        }
        grouped_bars(ax, labels, series, COLORS, fmt)
        ax.set_title(title, loc="left")
        ax.margins(y=0.1)  # room for the value labels
        if metric == "coverage":  # labels sit on the 80% line: give them a backing
            ax.axhline(INTERVAL_LEVEL, color=TEXT, lw=1, ls="--", zorder=1)
            for label in ax.texts:
                label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.set_ylim(0, 1.05)
    axes[0].legend(loc="upper right")
    fig.suptitle(
        "Live meet: predicting the total as lifts come in (test)", x=0.01, ha="left", color=TEXT
    )
    fig.tight_layout()
    save(fig, "analysis_live_meet")


def plot_experience(table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = table.index.to_numpy()
    ticks = [str(n) for n in x[:-1]] + [f"{MAX_N_PREV}+"]
    ax = axes[0]
    ax.plot(x, table.mae, color=COLORS[0], lw=2, marker="o", ms=6, label="MAE")
    ax.plot(x, table.half_width, color=COLORS[1], lw=2, marker="o", ms=6, label="80% half-width")
    for col in ["mae", "half_width"]:
        for xi in [x[0], x[-1]]:
            ax.annotate(
                f"{table[col][xi]:.0f}",
                (xi, table[col][xi]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color=TEXT_SECONDARY,
                fontsize=7,
            )
    ax.set(ylim=(0, 1.12 * table.half_width.max()), ylabel="kg", xlabel="earlier full-power meets")
    ax.set_title("Total error and predicted range", loc="left")
    ax.legend(loc="upper right")
    ax = axes[1]
    ax.plot(x, table.coverage, color=COLORS[2], lw=2, marker="o", ms=6)
    ax.axhline(INTERVAL_LEVEL, color=TEXT, lw=1, ls="--")
    ax.text(6, INTERVAL_LEVEL - 0.01, "80% target", ha="center", va="top", color=TEXT)
    ax.set(ylim=(0.6, 0.95), ylabel="share inside 80% range", xlabel="earlier full-power meets")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Coverage of the total", loc="left")
    for a in axes:
        a.set_xticks(x, ticks)
    fig.suptitle(
        "Error and coverage of the total by number of earlier meets (test)",
        x=0.01,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout()
    save(fig, "analysis_experience")


def plot_range_levels(levels: pd.DataFrame) -> None:
    """Actual minus nominal coverage per level (0 = the diagonal, honest ranges); panels per
    stage and segment, one line per target. The gaps are a few points, invisible on a 0-100%
    diagonal, so the diagonal is drawn flat."""
    stages = ["before meet", "after squat"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    panels = [(stage, seg) for stage in stages for seg in SEGMENTS]
    for ax, (stage, seg) in zip(axes, panels, strict=True):
        ax.axhline(0, color=TEXT, lw=1, ls="--", label="honest (actual = nominal)")
        panel = levels[(levels.stage == stage) & (levels.segment == seg)]
        for color, target in zip(COLORS, TARGETS, strict=False):
            line = panel[panel.target == target].sort_values("level")
            if not line.empty:
                gap = 100 * (line.coverage - line.level)
                ax.plot(line.level, gap, color=color, lw=2, marker="o", ms=6, label=target)
        ax.set_xticks(LEVELS, [f"{v:.0%}" for v in LEVELS])
        ax.set(xlim=(0.45, 1.0), ylim=(-5, 5), xlabel="nominal range level")
        ax.set_title(f"{seg} lifters, {stage}", loc="left")
    axes[0].set_ylabel("actual minus nominal coverage (points)")
    axes[0].text(0.47, 4.5, "too wide", va="top", color=TEXT_SECONDARY)
    axes[0].text(0.47, -4.5, "too narrow", va="bottom", color=TEXT_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=5, bbox_to_anchor=(0.0, 0.93), frameon=False)
    fig.suptitle(
        f"Are 50/80/95% ranges honest? All use the width factor fitted for {INTERVAL_LEVEL:.0%} "
        "(test)",
        x=0.01,
        y=0.99,
        ha="left",
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "analysis_range_levels")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse the joint lift predictions.")
    parser.add_argument("--model", default="nn_studentt_seq", help="checkpoint name")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Reading {EXAMPLES_PARQUET} and loading {args.model} ...", flush=True)
    df = pd.read_parquet(EXAMPLES_PARQUET)
    loaded = load_neural(args.model, df, device)
    lift_targets = PREDICTED[:3]
    rows = np.flatnonzero((df["split"] == "test") & df[lift_targets].notna().all(axis=1))
    part = df.iloc[rows]
    print(f"{len(rows):,} test rows with all three lifts", flush=True)
    loc, tril, nu = distribution_params(loaded, rows, device)
    dist = MultivariateStudentT(torch.tensor(nu), loc, tril)
    actual = torch.tensor(part[lift_targets].to_numpy(), dtype=loc.dtype)
    summary: list[tuple[str, str, str, float]] = [("model", "all", "df", nu)]

    print("Residual correlation and good-day analysis ...", flush=True)
    sd = marginal_sd(tril.numpy(), nu)
    z = (actual - loc).numpy() / sd
    plot_residual_correlation(z, correlation(tril.numpy()), summary)
    shift = {}  # known lift -> (N x 3) conditional shift in units of the unconditional sd
    for known in [0, 1]:
        cond = condition(dist, [known], actual[:, [known]])["mean"][:, :3]
        shift[known] = (cond - loc).numpy() / sd
    plot_good_day(z, shift, summary)

    print("Live-meet conditioning ...", flush=True)
    calib = loaded[3].calibration
    is_new = part["n_prev"].to_numpy() == 0
    factor = torch.tensor(np.where(is_new, calib["new"], calib["returning"]), dtype=loc.dtype)
    truth = part["TotalKg"].to_numpy()
    live = []
    for stage, observed in STAGES.items():
        if observed:
            preds = condition(dist, observed, actual[:, observed], INTERVAL_LEVEL, factor)
        else:
            preds = calibrate(predict(dist, INTERVAL_LEVEL), part, calib)
        total = {k: v[:, 3].numpy() for k, v in preds.items()}
        for seg, mask in zip(SEGMENTS, [~is_new, is_new], strict=True):
            sub = {k: v[mask] for k, v in total.items()}
            live.append({"group": (seg, stage), **interval_stats(truth[mask], sub)})
    for r in live:
        group = ", ".join(r["group"])
        summary += [("live_meet", group, m, r[m]) for m in ("mae", "width", "coverage")]
    plot_live_meet(live)

    print("Experience curve ...", flush=True)
    before = calibrate(predict(dist, INTERVAL_LEVEL), part, calib)
    total = pd.DataFrame({k: v[:, 3].numpy() for k, v in before.items()})
    total["truth"], total["bucket"] = truth, experience_bucket(part["n_prev"]).to_numpy()
    experience = pd.DataFrame(
        {
            b: {**interval_stats(g.truth.to_numpy(), _arrays(g)), "n": len(g)}
            for b, g in total.groupby("bucket")
        }
    ).T
    experience["half_width"] = experience["width"] / 2
    plot_experience(experience)
    for b, r in experience.iterrows():
        bucket = f"{b}+" if b == MAX_N_PREV else str(b)
        summary += [
            ("experience", f"n_prev {bucket}", m, float(r[m]))
            for m in ["n", "mae", "half_width", "coverage"]
        ]

    print("Coverage at several range levels ...", flush=True)
    truth_all = part[PREDICTED].to_numpy()
    rows_levels = []
    for level in LEVELS:
        stage_preds = {
            "before meet": calibrate(predict(dist, level), part, calib),
            "after squat": condition(dist, [0], actual[:, [0]], level, factor),
        }
        for stage, preds in stage_preds.items():
            low, high = preds["low"].numpy(), preds["high"].numpy()
            for seg, mask in zip(SEGMENTS, [~is_new, is_new], strict=True):
                shares = coverage(truth_all[mask], low[mask], high[mask])
                for target, share in zip(TARGETS, shares, strict=True):
                    if stage == "after squat" and target == "squat":
                        continue  # known exactly
                    rows_levels.append((stage, seg, target, level, float(share)))
    levels = pd.DataFrame(rows_levels, columns=["stage", "segment", "target", "level", "coverage"])
    plot_range_levels(levels)
    summary += [
        ("range_levels", f"{stage}, {seg}, {target}", f"coverage_{level:.0%}", share)
        for stage, seg, target, level, share in rows_levels
    ]
    pivot = levels.pivot_table("coverage", ["stage", "segment", "level"], "target", sort=False)
    print(pivot[[t for t in TARGETS if t in pivot]].to_string(float_format="%.3f"))

    table = pd.DataFrame(summary, columns=["analysis", "group", "metric", "value"])
    print(table.to_string(index=False, float_format="%.3f"))
    path = RESULTS_DIR / "analysis_summary.csv"
    table.to_csv(path, index=False, float_format="%.4f")
    print(f"Summary written to {path}")


if __name__ == "__main__":
    main()
