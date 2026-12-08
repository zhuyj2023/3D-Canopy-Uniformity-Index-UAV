"""Plot Figure 7 using the updated 2022 repeated holdout yield results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

from yield_models import S2_MODEL


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "04_fig7_yield_prediction" / "01_model_results"
OUTPUT = ROOT / "figures" / "Fig7_2022_yield_prediction_short_labels"
SCOPE = "mean_stage_predictions"
YIELD_UNIT = "kg/ha"
BASELINE = "RF_yield_pre"
MODEL_3DUI = S2_MODEL
MODEL_2D = "SHIFT2D_unique_pooled"
PURPLE = "#785597"
BLUE = "#1F54A7"
INK = "#22323C"
GRID = "#E4E8EB"
N_SPLITS, N_TRAIN, N_TEST, N_POOLED = 100, 39, 17, 56
MODELS = {
    "raw_yield_pre": ("Direct forecast", "#6C7883"),
    BASELINE: ("RF baseline", "#556576"),
    "B_CGI3": ("RF + CGI", "#917C69"),
    "B_geometry": ("RF + LiDAR geometry", "#917C69"),
    "B_H20": ("RF + height-layer means", "#55928B"),
    MODEL_2D: ("RF + matched 2D GLCM", PURPLE),
    MODEL_3DUI: ("RF + 3DUI", BLUE),
}
REFERENCES = {model: label for model, (label, _) in MODELS.items() if model != MODEL_3DUI}


def read_tables(source):
    def read(filename):
        table = pd.read_csv(source / filename, float_precision="round_trip")
        return table.loc[table.preset.eq(SCOPE) & table.model.isin(MODELS)].copy()

    pooled = read("pooled56_plot_predictions.csv")
    scores = read("metrics_by_split.csv")
    summary = read("main_summary.csv").set_index("model", verify_integrity=True)
    pairs = read("paired_deltas.csv")
    pairs = pairs.loc[pairs.model.eq(MODEL_3DUI) & pairs.reference.isin(REFERENCES)].set_index(
        "reference", verify_integrity=True)
    labels = pooled.pivot(index="Plot_ID", columns="model", values="observed")
    if (set(labels.columns) != set(MODELS) or labels.shape[0] != N_POOLED
            or labels.isna().any().any() or not labels.nunique(axis=1).eq(1).all()
            or not pooled.heldout_splits.between(1, N_SPLITS).all()
            or not pooled.groupby("model").heldout_splits.sum().eq(N_SPLITS * N_TEST).all()
            or not np.isfinite(pooled.predicted).all()):
        raise ValueError("Expected complete predictions for the same 56 plots across all seven displayed models.")

    split_scores = scores.pivot(index="split", columns="model", values=["R2", "RMSE"])
    if (list(split_scores.index) != list(range(1, N_SPLITS + 1))
            or set(split_scores.columns.get_level_values("model")) != set(MODELS)
            or not scores.n_predictions.eq(N_TEST).all() or not np.isfinite(split_scores.to_numpy()).all()):
        raise ValueError("Expected all 100 test splits with 17 predictions per model and split.")
    if set(summary.index) != set(MODELS) or not summary.pooled_plot_count.eq(N_POOLED).all():
        raise ValueError("Unexpected models or plot counts in the outcome summary.")

    for model, block in pooled.groupby("model"):
        residual = block.observed - block.predicted
        ss_res = (residual ** 2).sum()
        ss_tot = ((block.observed - block.observed.mean()) ** 2).sum()
        actual = [1 - ss_res / ss_tot, np.sqrt(ss_res / len(block)), split_scores["R2"][model].mean()]
        expected = summary.loc[model, ["pooled56_R2", "pooled56_RMSE", "mean_R2"]].to_numpy(float)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)

    if set(pairs.index) != set(REFERENCES) or not pairs.n_splits.eq(N_SPLITS).all():
        raise ValueError("Expected six paired comparisons, each based on all 100 splits.")
    for metric in ("R2", "RMSE"):
        for ref in REFERENCES:
            difference = split_scores[metric][MODEL_3DUI] - split_scores[metric][ref]
            mean = difference.mean()
            half = t.ppf(.975, N_SPLITS - 1) * difference.std(ddof=1) * np.sqrt(1 / N_SPLITS + N_TEST / N_TRAIN)
            expected = pairs.loc[ref, [f"delta_{metric}", f"{metric}_CI95_low", f"{metric}_CI95_high"]].to_numpy(float)
            np.testing.assert_allclose([mean, mean - half, mean + half], expected, atol=1e-10, rtol=0)
    return pooled, scores, summary, pairs.loc[list(REFERENCES)]


def style_axes(ax, grid_axis="x", scatter=False):
    hidden = ["top", "right"] if scatter else ["top", "right", "left"]
    ax.spines[hidden].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#68737B")
        ax.spines[side].set_linewidth(0.75)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.55)
    ax.tick_params(colors=INK, length=3, width=0.65)
    if not scatter:
        ax.tick_params(axis="y", length=0)


def scatter_panel(ax, pooled, stats, model, title, limits):
    rows = pooled.loc[pooled.model.eq(model)]
    color = MODELS[model][1]
    ax.plot(limits, limits, ls=(0, (3, 3)), color="#7B848B", linewidth=1, zorder=1)
    ax.scatter(rows.observed, rows.predicted, s=32, color=color, alpha=.8, edgecolor="white",
               linewidth=.45, zorder=2)
    ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel=f"Measured yield ({YIELD_UNIT})",
           ylabel=f"Predicted yield ({YIELD_UNIT})")
    ax.xaxis.set_major_locator(MultipleLocator(2000))
    ax.yaxis.set_major_locator(MultipleLocator(2000))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.set_title(title, pad=9)
    annotation = f"R² = {stats.pooled56_R2:.2f}\nRMSE = {stats.pooled56_RMSE:.2f} {YIELD_UNIT}\nn = {N_POOLED} plots"
    ax.text(.035, .95, annotation, ha="left", va="top", transform=ax.transAxes, color=INK,
            fontsize=11, linespacing=1.27)
    style_axes(ax, "both", scatter=True)


def distribution_panel(ax, scores):
    jitter = np.random.default_rng(90217).uniform(-.15, .15, N_SPLITS)
    left = np.floor((scores.R2.min() - .045) * 2) / 2
    ax.set_xlim(left, 1)
    ax.axvline(0, linestyle=(0, (3, 3)), color="#788492", linewidth=.8, zorder=1)
    ax.text(1.022, 1.023, "Mean", transform=ax.transAxes, ha="left", va="bottom", fontsize=10)
    ax.set_title("Test R² across 100 splits", pad=11)
    for y, (model, (_, color)) in enumerate(MODELS.items()):
        values = scores.loc[scores.model.eq(model)].sort_values("split").R2.to_numpy()
        lower, median, upper = np.quantile(values, [.25, .5, .75])
        ax.add_patch(Rectangle((lower, y - .215), upper - lower, .43, facecolor=color,
                               alpha=.17, edgecolor="none", zorder=2))
        ax.scatter(values, y + jitter, s=12, color=color, alpha=.36, linewidths=0, zorder=3)
        ax.add_patch(Rectangle((lower, y - .215), upper - lower, .43, facecolor="none",
                               edgecolor=color, linewidth=.8, zorder=4))
        ax.vlines(median, y - .215, y + .215, color=color, linewidth=1.32, zorder=5)
        mean = values.mean()
        ax.scatter(mean, y, marker="D", s=31, facecolor="white", edgecolor=color, linewidth=.95, zorder=6)
        ax.text(1.025, y, f"{mean:.3f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=color, fontsize=10)
    ax.set_ylim(len(MODELS) - .47, -.58)
    ax.set_yticks(np.arange(len(MODELS)), [name for name, _ in MODELS.values()], fontsize=10.5)
    ax.get_yticklabels()[list(MODELS).index(MODEL_2D)].set_color(PURPLE)
    ax.set_xlabel("Test R²")
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    style_axes(ax)


def interval_panel(ax, pairs, metric, labels):
    means = pairs[f"delta_{metric}"].to_numpy()
    lower = pairs[f"{metric}_CI95_low"].to_numpy()
    upper = pairs[f"{metric}_CI95_high"].to_numpy()
    y = np.arange(len(pairs))
    for i, comparator in enumerate(pairs.index):
        ax.errorbar(means[i], y[i], xerr=[[means[i] - lower[i]], [upper[i] - means[i]]],
                    fmt="o", color=PURPLE if comparator == MODEL_2D else BLUE,
                    markersize=4.8, elinewidth=1.25, capsize=3, zorder=3)
    ax.axvline(0, linestyle=(0, (3, 3)), color="#788492", linewidth=.85, zorder=1)
    span = upper.max() - lower.min()
    ax.set(xlim=(lower.min() - .08 * span, upper.max() + .08 * span), ylim=(len(y) - .4, -.6),
           xlabel="ΔR²" if metric == "R2" else f"ΔRMSE ({YIELD_UNIT})")
    ax.set_yticks(y, labels=list(REFERENCES.values()) if labels else [""] * len(y), fontsize=10.5)
    if labels:
        ax.get_yticklabels()[-1].set_color(PURPLE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=metric == "RMSE"))
    if metric == "R2":
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    style_axes(ax)


def draw(pooled, scores, summary, pairs, destination):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
        "axes.titlesize": 14, "axes.labelcolor": INK, "text.color": INK, "svg.fonttype": "none",
        "svg.hashsalt": "fig7-maize-yield",
    })
    fig = plt.figure(figsize=(13, 10), facecolor="white")
    fig.suptitle("Maize yield prediction across 100 plot-level holdouts", y=.977, fontsize=20, fontweight="bold")
    fig.text(.5, .939, "2022 evaluation with 39 training plots and 17 test plots per split", ha="center", fontsize=12)
    first = fig.add_axes([.161, .533, .264, .343])
    second = fig.add_axes([.656, .533, .264, .343])
    distribution = fig.add_axes([.191, .169, .296, .267])
    effect_r2 = fig.add_axes([.711, .169, .112, .267])
    effect_rmse = fig.add_axes([.849, .169, .119, .267])

    observed = pooled.loc[pooled.model.isin([BASELINE, MODEL_3DUI]), ["observed", "predicted"]].to_numpy()
    limits = np.floor(observed.min() / 1000) * 1000, np.ceil(observed.max() / 1000) * 1000
    scatter_panel(first, pooled, summary.loc[BASELINE], BASELINE, "RF baseline (yield_pre only)", limits)
    scatter_panel(second, pooled, summary.loc[MODEL_3DUI], MODEL_3DUI, MODELS[MODEL_3DUI][0], limits)
    distribution_panel(distribution, scores)
    interval_panel(effect_r2, pairs, "R2", labels=True)
    interval_panel(effect_rmse, pairs, "RMSE", labels=False)
    fig.text(.813, .455, "Paired differences for RF + 3DUI", ha="center", fontsize=14)
    for label, x, y in (("a", .052, .888), ("b", .551, .888), ("c", .052, .456), ("d", .551, .456)):
        fig.text(x, y, label, fontsize=19, fontweight="bold", va="center")
    fig.text(.5, .077, "a–b, one mean held-out prediction per plot across repeated splits. Dashed line, 1:1.",
             ha="center", fontsize=10.5)
    fig.text(.5, .052, "c, dots are split scores, boxes show the interquartile range, and diamonds mark the mean.",
             ha="center", fontsize=10.5)
    fig.text(.5, .027, "d, estimates are 3DUI minus the comparator. Intervals are 95% and correct for overlapping splits.",
             ha="center", fontsize=10.5)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(destination.with_suffix(suffix), dpi=300, facecolor="white",
                    metadata={"Date": None} if suffix == ".svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    draw(*read_tables(args.source), args.output)


if __name__ == "__main__":
    main()



