"""Draw matched holdout and fixed-indicator comparisons for Figure 6."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from plot_fig6_season_and_stages import (COLORS, CORR, DELTA, FAMILIES, N_SPLITS, SCOPES,
                                         paired_panel, style_axes)
from result_paths import FIG6_DATA, FIXED_INDICATORS, ROOT


HOLDOUT = FIG6_DATA
FIXED = FIXED_INDICATORS
OUTPUT = ROOT / "figures" / "Fig6_2022_stage_dependent_3dui"
STAGES = ("V6", "V12", "R2")
FIXED_FAMILIES = ("3D_texture_3DUI", "height_whole_point")
METHODS = ("Pearson", "Partial Pearson")
HIGHLIGHT = "#F2F6FA"


def load_tables(holdout, fixed):
    scope = pd.read_csv(holdout / "stage_and_season_comparison.csv", float_precision="round_trip")
    paired = pd.read_csv(holdout / "paired_differences.csv", float_precision="round_trip")
    stage = pd.read_csv(fixed / "stage_association_summary.csv", float_precision="round_trip")
    individual = pd.read_csv(fixed / "stage_associations.csv", float_precision="round_trip")

    expected_scope = pd.MultiIndex.from_product([SCOPES, FAMILIES], names=["scope", "family"])
    scope = scope.set_index(list(expected_scope.names), verify_integrity=True)
    if (set(scope.index) != set(expected_scope) or not scope[CORR].between(0, 1).all()
            or not scope["n_splits"].eq(N_SPLITS).all()):
        raise ValueError("Expected both selected feature sets for each scope across all 100 splits.")
    if (set(paired["scope"]) != set(SCOPES) or paired.duplicated(["scope", "split"]).any()
            or any(set(rows["split"]) != set(range(1, N_SPLITS + 1)) for _, rows in paired.groupby("scope"))
            or not paired[DELTA].between(-1, 1).all()):
        raise ValueError("Expected 100 paired differences for each scope.")
    np.testing.assert_allclose(paired[DELTA], paired[FAMILIES[0]] - paired[FAMILIES[1]], rtol=0, atol=1e-12)
    scope_means = paired.groupby("scope")[list(FAMILIES)].mean().stack().reindex(expected_scope)
    np.testing.assert_allclose(scope.reindex(expected_scope)[CORR], scope_means, rtol=0, atol=1e-12)

    expected_stage = pd.MultiIndex.from_product(
        [METHODS, STAGES, FIXED_FAMILIES], names=["method", "stage", "feature_family"])
    stage = stage.set_index(list(expected_stage.names), verify_integrity=True)
    feature_counts = {FIXED_FAMILIES[0]: 32, FIXED_FAMILIES[1]: 36}
    if (set(stage.index) != set(expected_stage) or not stage["mean_abs_r"].between(0, 1).all()
            or not stage["n_plots_min"].eq(56).all() or not stage["n_plots_max"].eq(56).all()
            or not stage["n_features"].eq(stage.index.get_level_values("feature_family").map(feature_counts)).all()
            or not stage["n_features"].eq(stage["n_tested"]).all()):
        raise ValueError("Expected all 68 fixed indicators to have results for 56 plots per stage.")
    individual_keys = list(expected_stage.names)
    if (individual.duplicated([*individual_keys, "feature"]).any()
            or not individual["n"].eq(56).all() or not individual["abs_r"].between(0, 1).all()):
        raise ValueError("Expected each fixed indicator to have one finite correlation per stage and method.")
    detail = individual.groupby(individual_keys)["abs_r"]
    np.testing.assert_array_equal(detail.size().reindex(expected_stage), stage["n_features"].reindex(expected_stage))
    np.testing.assert_allclose(detail.mean().reindex(expected_stage), stage["mean_abs_r"].reindex(expected_stage),
                               rtol=0, atol=1e-12)
    return scope[CORR].unstack("family").loc[list(SCOPES), list(FAMILIES)], paired, individual


def bar_panel(ax, means, title, ylabel):
    names = list(means.index)
    x = np.arange(len(names))
    v12 = names.index("V12")
    ax.axvspan(v12 - 0.45, v12 + 0.45, color=HIGHLIGHT, linewidth=0, zorder=0)
    for shift, color, values in zip((-0.17, 0.17), COLORS, means.to_numpy().T):
        positions = x + shift
        ax.bar(positions, values, width=0.32, color=color, linewidth=0)
        for position, value in zip(positions, values):
            ax.text(position, value + 0.017, f"{value:.2f}", ha="center", va="bottom", fontsize=10.7)
    style_correlation_panel(ax, names, title, ylabel)


def style_correlation_panel(ax, names, title, ylabel):
    x = np.arange(len(names))
    ax.set(xlim=(-0.55, len(names) - 0.45), ylim=(0, 1), ylabel=ylabel)
    ax.set_xticks(x, names)
    ax.get_xticklabels()[names.index("V12")].set_fontweight("bold")
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_title(title, pad=8)
    style_axes(ax, "y")


def fixed_panel(ax, rows, title, ylabel):
    ax.axvspan(0.55, 1.45, color=HIGHLIGHT, linewidth=0, zorder=0)
    rng = np.random.default_rng(2022)
    for j, stage in enumerate(STAGES):
        for offset, family, color in zip((-0.18, 0.18), FIXED_FAMILIES, COLORS):
            abs_r = rows.loc[rows["stage"].eq(stage) & rows["feature_family"].eq(family), "abs_r"].to_numpy()
            center = j + offset
            positions = center + rng.uniform(-0.10, 0.08, len(abs_r))
            ax.scatter(positions, abs_r, s=19, color=color, linewidths=0, alpha=0.36, zorder=2)
            mean = abs_r.mean()
            ax.scatter(center, mean, marker="D", s=42, facecolor=color,
                       edgecolor="white", linewidths=0.8, zorder=3)
            ax.text(center + 0.115, mean, f"{mean:.2f}", ha="left", va="center", fontsize=10.7)
    style_correlation_panel(ax, list(STAGES), title, ylabel)


def row_legend(fig, y, labels):
    fig.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(COLORS, labels)],
               loc="center", bbox_to_anchor=(0.5, y), frameon=False, ncol=2,
               handlelength=1.7, columnspacing=2.3, fontsize=10.5)


def draw(scope, paired, fixed, output):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "axes.unicode_minus": True, "font.size": 11, "axes.titlesize": 13.5,
                         "axes.linewidth": 0.70, "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(13, 8.5), facecolor="white")
    fig.suptitle("Yield associations of 3DUI across maize growth stages",
                 fontsize=20, fontweight="bold", y=0.979)
    fig.text(0.5, 0.924, "Held-out comparison across 100 splits with 17 plots per split",
             ha="center", va="center", fontsize=12, fontweight="bold")
    row_legend(fig, 0.891, ("Selected 3DUI (20 per split)", "Height-layer means (20 per split)"))

    fig.text(0.5, 0.448, "Fixed indicator set evaluated on 56 plots per stage",
             ha="center", va="center", fontsize=12, fontweight="bold")
    row_legend(fig, 0.415, ("3D texture and 3DUI (32)", "Height-layer and whole-point statistics (36)"))

    panel_a = fig.add_axes([0.124, 0.535, 0.325, 0.295])
    panel_b = fig.add_axes([0.620, 0.535, 0.325, 0.295])
    panel_c = fig.add_axes([0.124, 0.104, 0.325, 0.249])
    panel_d = fig.add_axes([0.620, 0.104, 0.325, 0.249])
    for label, x, y in (("a", 0.052, 0.852), ("b", 0.536, 0.852),
                        ("c", 0.052, 0.370), ("d", 0.536, 0.370)):
        fig.text(x, y, label, fontsize=17, fontweight="bold", va="center")

    bar_panel(panel_a, scope, "Associations by time window", "Mean held-out |Pearson r|")
    paired_panel(panel_b, paired)
    for method, ax, title, ylabel in zip(
            METHODS, (panel_c, panel_d), ("Unadjusted", "Adjusted for cultivar and nitrogen rate"),
            ("|Pearson r|", "|Partial Pearson r|")):
        fixed_panel(ax, fixed.loc[fixed["method"].eq(method)], title, ylabel)

    fig.text(0.5, 0.059, "Whole-season values use the mean of each plot’s V6, V12 and R2 feature values.",
             ha="center", fontsize=9.5)
    fig.text(0.5, 0.038, "In b, boxes show the interquartile range and counts give the splits with a positive difference.",
             ha="center", fontsize=9.5)
    fig.text(0.5, 0.017, "Dots in c and d represent individual indicators. Diamonds represent means in b, c and d.",
             ha="center", fontsize=9.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(output.with_suffix(suffix), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--fixed", type=Path, default=FIXED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    draw(*load_tables(args.holdout, args.fixed), args.output)


if __name__ == "__main__":
    main()
