"""Draw Figures 4 and 5 for feature selection within the active-learning training data."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

from plot_fig4_three_feature_sets import RANDOM_METHODS, draw as draw_fig4, read_results
from result_paths import NESTED_FEATURE_SELECTION, ROOT



RESULTS = NESTED_FEATURE_SELECTION
FIGURES = ROOT / "figures"
FIG4_NAME = "Fig4_2022_VI_TI_VITI_AL_training_selection"
FIG5_NAME = "Fig5_2022_VITI_AL_training_selection"

TARGETS = {
    "AGB": ("AGB", "kg/ha"),
    "LCC": ("LCC", "μg/cm²"),
    "PNC": ("PNC", "percentage points"),
    "yield": ("Yield", "kg/ha"),
}
COUNTS = [4, 8, 12, 16]
SCORE = "#15528B"
ERROR = "#447BBC"
NORMALIZED_ERROR = "#328984"
METRICS = ["R2_mean", "RMSE_mean", "nRMSE_mean"]


def configure_y_axis(axis, values, color, bottom_padding, top_padding):
    span = max(float(np.ptp(values)), 0.04)
    axis.set_ylim(float(values.min()) - bottom_padding * span,
                  float(values.max()) + top_padding * span)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.tick_params(axis="y", colors=color, labelsize=8, length=3, pad=2)


def read_fig5(summary_path, frequency_path):
    summary = pd.read_csv(summary_path, float_precision="round_trip")
    frequency = pd.read_csv(frequency_path)
    if (set(frequency["target"]) != set(TARGETS)
            or not frequency["requested_count"].isin(COUNTS).all()
            or frequency.duplicated(["target", "requested_count"]).any()
            or not (frequency["splits"].between(0, 100) & frequency["splits"].mod(1).eq(0)).all()):
        raise ValueError("Invalid frequencies for the training-selected feature counts.")
    frequency = frequency.pivot(index="target", columns="requested_count", values="splits")
    frequency = frequency.reindex(index=TARGETS, columns=COUNTS).fillna(0).astype(int)
    if not frequency.sum(axis=1).eq(100).all():
        raise ValueError("The selection frequencies must sum to 100 splits per target.")

    curves, selected = {}, {}
    for target in TARGETS:
        scope, n = ("plot_once", 17) if target == "yield" else ("pooled_stages", 51)
        rows = summary.loc[summary["target"].eq(target) & summary["scope"].eq(scope)]
        if (len(rows) != len(COUNTS) + 1 or not rows["n_splits"].eq(100).all()
                or not rows["n_per_split"].eq(n).all()
                or not np.isfinite(rows[METRICS].to_numpy()).all()):
            raise ValueError(f"{target}: expected complete mean scores from 100 test splits of size {n}.")
        fixed = rows.loc[rows["selection"].eq("fixed_count")].sort_values("requested_count")
        adaptive = rows.loc[rows["selection"].eq("train_cv")]
        if fixed["requested_count"].tolist() != COUNTS or len(adaptive) != 1:
            raise ValueError(f"{target}: expected one row for each requested count and one train-CV row.")
        curves[target] = fixed
        selected[target] = adaptive.iloc[0]
    return curves, selected, frequency


def count_panel(figure, bounds, letter, label, unit, rows):
    r2_ax = figure.add_axes(bounds)
    rmse_ax = r2_ax.twinx()
    nrmse_ax = r2_ax.twinx()
    nrmse_ax.spines["right"].set_position(("axes", 1.36))
    for axis in (rmse_ax, nrmse_ax):
        for side in ("left", "top", "bottom"):
            axis.spines[side].set_visible(False)
        axis.patch.set_visible(False)
    for side in ("right", "top"):
        r2_ax.spines[side].set_visible(False)
    r2_ax.set_zorder(nrmse_ax.get_zorder() + 1)
    r2_ax.patch.set_visible(False)

    x = rows["requested_count"]
    r2_ax.plot(x, rows["R2_mean"], "o-", color=SCORE, linewidth=1.45, markersize=4.2)
    rmse_ax.plot(x, rows["RMSE_mean"], "s--", color=ERROR, linewidth=1.25, markersize=4)
    nrmse_ax.plot(x, rows["nRMSE_mean"], "^-.", color=NORMALIZED_ERROR, linewidth=1.25, markersize=4.5)
    x_padding = .07 * (x.max() - x.min())
    r2_ax.set(xlim=(x.min() - x_padding, x.max() + x_padding), xticks=x,
              xlabel="Requested number of features", ylabel="R²")
    r2_ax.tick_params(axis="x", labelsize=9, length=3, pad=2)
    rmse_ax.set_ylabel(f"RMSE ({unit})", color=ERROR, fontsize=8.5, labelpad=2)
    nrmse_ax.set_ylabel("nRMSE (%)", color=NORMALIZED_ERROR, fontsize=8.5, labelpad=2)
    rmse_ax.spines["right"].set_color(ERROR)
    nrmse_ax.spines["right"].set_color(NORMALIZED_ERROR)
    configure_y_axis(r2_ax, rows["R2_mean"], "black", .28, .36)
    r2_low, r2_high = r2_ax.get_ylim()
    r2_ax.yaxis.set_major_locator(MultipleLocator(.01 if r2_high - r2_low <= .06 else .02))
    configure_y_axis(rmse_ax, rows["RMSE_mean"], ERROR, .17, .40)
    configure_y_axis(nrmse_ax, rows["nRMSE_mean"], NORMALIZED_ERROR, .50, .21)
    r2_ax.set_title(label, fontsize=14, pad=8)
    r2_ax.text(-.23, 1.065, letter, transform=r2_ax.transAxes, fontsize=17, fontweight="bold")


def selection_panel(figure, selected, frequency):
    ax = figure.add_axes([.515, .125, .447, .297])
    ax.axis("off")
    ax.text(-.085, 1.025, "e", fontsize=17, fontweight="bold", transform=ax.transAxes)
    ax.text(.5, .974, "Feature counts selected by training-side cross-validation", fontsize=13,
            ha="center", transform=ax.transAxes)
    ax.text(.315, .854, "Splits selecting each requested count", ha="center", fontsize=9,
            transform=ax.transAxes)
    ax.text(.767, .854, "Mean held-out performance", ha="center", fontsize=9, transform=ax.transAxes)
    cells = [[TARGETS[target][0], *frequency.loc[target].astype(str),
              *[f"{selected[target][metric]:.2f}" for metric in METRICS]] for target in TARGETS]
    table = ax.table(cellText=cells, colLabels=["Target", *map(str, COUNTS), "R²", "RMSE", "nRMSE"],
                     cellLoc="center", colWidths=[.13, .09, .09, .09, .09, .13, .17, .21],
                     bbox=[0, .075, 1, .72])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#CFE4F0" if row == 0 else ("#EFF5F9" if row % 2 else "#F9FBFD"))


def draw_fig5(curves, selected, frequency, output):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "axes.linewidth": .8, "font.size": 10, "svg.fonttype": "path"})
    figure = plt.figure(figsize=(12, 8.5), facecolor="white")
    figure.suptitle("Effect of feature count on prediction performance in 2022", y=.974,
                    fontsize=17, fontweight="bold")
    handles = [Line2D([], [], color=SCORE, marker="o", label="R²", markersize=4),
               Line2D([], [], color=ERROR, marker="s", linestyle="--", label="RMSE", markersize=4),
               Line2D([], [], color=NORMALIZED_ERROR, marker="^", linestyle="-.",
                      label="nRMSE", markersize=4.5)]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .933), ncol=3,
                  frameon=False, fontsize=10)

    origins = ((.074, .556), (.392, .556), (.710, .556), (.208, .117))
    for (target, (label, unit)), letter, (left, bottom) in zip(TARGETS.items(), "abcd", origins):
        count_panel(figure, [left, bottom, .157, .293], letter, label, unit, curves[target])
    selection_panel(figure, selected, frequency)
    figure.text(.077, .043,
                "VI+TI predictors. Points are means across 100 plot-level splits in 2022. "
                "When fewer ranked features are available, all are used.", fontsize=9.5)

    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".png", ".svg"):
        figure.savefig(output.with_suffix(extension), dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    parser.add_argument("--figure", choices=("4", "5", "both"), default="both")
    args = parser.parse_args()
    if args.figure in ("4", "both"):
        fig4_data = read_results(args.results_dir / "fig4_nested_summary.csv", RANDOM_METHODS)
        draw_fig4(fig4_data, args.output_dir / FIG4_NAME, RANDOM_METHODS)
    if args.figure in ("5", "both"):
        fig5_data = read_fig5(args.results_dir / "fig5_nested_summary.csv",
                              args.results_dir / "fig5_selected_count_frequency.csv")
        draw_fig5(*fig5_data, args.output_dir / FIG5_NAME)


if __name__ == "__main__":
    main()
