"""Plot the test R² distributions and paired differences from 100 plot-level holdouts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from yield_models import S2_MODEL, confidence


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "04_fig7_yield_prediction" / "01_model_results"
OUTPUT = ROOT / "figures" / "Fig7_2022_yield_prediction_short_labels"
SCOPE = "mean_stage_predictions"
BASELINE = "RF_yield_pre"
MODEL_3DUI = S2_MODEL
MODEL_2D = "SHIFT2D_unique_pooled"
PURPLE = "#785597"
BLUE = "#1F54A7"
INK = "#22323C"
GRID = "#E4E8EB"
N_SPLITS, N_TRAIN, N_TEST = 100, 39, 17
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

    scores = read("metrics_by_split.csv")
    summary = read("main_summary.csv").set_index("model", verify_integrity=True)
    pairs = read("paired_deltas.csv")
    pairs = pairs.loc[pairs.model.eq(MODEL_3DUI) & pairs.reference.isin(REFERENCES)].set_index(
        "reference", verify_integrity=True)
    split_scores = scores.pivot(index="split", columns="model", values="R2")
    if (list(split_scores.index) != list(range(1, N_SPLITS + 1))
            or set(split_scores.columns) != set(MODELS)
            or not scores.n_predictions.eq(N_TEST).all() or not np.isfinite(split_scores.to_numpy()).all()):
        raise ValueError("Expected all 100 test splits with 17 predictions per model and split.")
    if set(summary.index) != set(MODELS) or not summary.n_splits.eq(N_SPLITS).all():
        raise ValueError("Expected one 100-split mean per model.")
    np.testing.assert_allclose(split_scores.mean().loc[list(MODELS)], summary.loc[list(MODELS), "mean_R2"],
                               atol=1e-10, rtol=0)

    if set(pairs.index) != set(REFERENCES) or not pairs.n_splits.eq(N_SPLITS).all():
        raise ValueError("Expected six paired comparisons, each based on all 100 splits.")
    for reference in REFERENCES:
        differences = split_scores[MODEL_3DUI] - split_scores[reference]
        lower, upper = confidence(differences, n_train=N_TRAIN, n_test=N_TEST)
        expected = pairs.loc[reference, ["delta_R2", "R2_CI95_low", "R2_CI95_high"]].to_numpy(float)
        np.testing.assert_allclose([differences.mean(), lower, upper], expected, atol=1e-10, rtol=0)
    return split_scores.loc[:, list(MODELS)], pairs.loc[list(REFERENCES)]


def style_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#68737B")
    ax.spines["bottom"].set_linewidth(0.75)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.tick_params(colors=INK, length=3, width=0.65)
    ax.tick_params(axis="y", length=0)


def distribution_panel(ax, scores):
    jitter = np.random.default_rng(90217).uniform(-.15, .15, N_SPLITS)
    left = np.floor((scores.to_numpy().min() - .045) * 2) / 2
    ax.set_xlim(left, 1)
    ax.axvline(0, linestyle=(0, (3, 3)), color="#788492", linewidth=.8, zorder=1)
    ax.text(1.025, 1.023, "Mean", transform=ax.transAxes, ha="left", va="bottom", fontsize=10)
    ax.set_title("Test R² across 100 splits", pad=12)
    for y, (model, (_, color)) in enumerate(MODELS.items()):
        values = scores[model].to_numpy()
        lower, median, upper = np.quantile(values, [.25, .5, .75])
        ax.add_patch(Rectangle((lower, y - .215), upper - lower, .43, facecolor=color,
                               alpha=.17, edgecolor="none", zorder=2))
        ax.scatter(values, y + jitter, s=13, color=color, alpha=.36, linewidths=0, zorder=3)
        ax.add_patch(Rectangle((lower, y - .215), upper - lower, .43, facecolor="none",
                               edgecolor=color, linewidth=.8, zorder=4))
        ax.vlines(median, y - .215, y + .215, color=color, linewidth=1.32, zorder=5)
        mean = values.mean()
        ax.scatter(mean, y, marker="D", s=32, facecolor="white", edgecolor=color, linewidth=.95, zorder=6)
        ax.text(1.025, y, f"{mean:.4f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=color, fontsize=10)
    ax.set_ylim(len(MODELS) - .47, -.58)
    ax.set_yticks(np.arange(len(MODELS)), [name for name, _ in MODELS.values()], fontsize=10.5)
    ax.get_yticklabels()[list(MODELS).index(MODEL_2D)].set_color(PURPLE)
    ax.set_xlabel("Test R²")
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    style_axes(ax)


def interval_panel(ax, pairs):
    means = pairs.delta_R2.to_numpy()
    lower = pairs.R2_CI95_low.to_numpy()
    upper = pairs.R2_CI95_high.to_numpy()
    y = np.arange(len(pairs))
    for i, comparator in enumerate(pairs.index):
        ax.errorbar(means[i], y[i], xerr=[[means[i] - lower[i]], [upper[i] - means[i]]],
                    fmt="o", color=PURPLE if comparator == MODEL_2D else BLUE,
                    markersize=5.4, elinewidth=1.30, capsize=3.2, zorder=3)
    ax.axvline(0, linestyle=(0, (3, 3)), color="#788492", linewidth=.85, zorder=1)
    span = upper.max() - lower.min()
    ax.set(xlim=(lower.min() - .08 * span, upper.max() + .08 * span), ylim=(len(y) - .4, -.6),
           xlabel="ΔR² (RF + 3DUI minus comparator)")
    ax.set_title("Paired R² differences", pad=12)
    ax.set_yticks(y, labels=list(REFERENCES.values()), fontsize=10.5)
    ax.get_yticklabels()[-1].set_color(PURPLE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    style_axes(ax)


def draw(scores, pairs, destination):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
        "axes.titlesize": 14, "axes.labelcolor": INK, "text.color": INK, "svg.fonttype": "none",
        "svg.hashsalt": "fig7-maize-yield",
    })
    fig = plt.figure(figsize=(13, 5.5), facecolor="white")
    fig.suptitle("Maize yield prediction across 100 plot-level holdouts", y=.968, fontsize=20, fontweight="bold")
    fig.text(.5, .887, "2022 evaluation with 39 development plots and 17 held-out plots per split",
             ha="center", fontsize=12)
    distribution_panel(fig.add_axes([.176, .230, .294, .515]), scores)
    interval_panel(fig.add_axes([.671, .230, .295, .515]), pairs)

    for label, x in (("a", .033), ("b", .527)):
        fig.text(x, .789, label, fontsize=19, fontweight="bold", va="center")
    fig.text(.033, .082, "Dots represent splits, boxes span the interquartile range, and diamonds mark means.",
             fontsize=9.5)
    fig.text(.527, .082, "Bars show 95% confidence intervals corrected for overlap between splits.", fontsize=9.5)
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
