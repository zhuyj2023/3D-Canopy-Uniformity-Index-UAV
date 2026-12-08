"""Axes style, scope definitions and paired differences for Figure 6."""

from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np


BLUE = "#1F54A7"
TEAL = "#71B7B3"
INK = "#22323C"
GRID = "#E4E8EB"

FAMILIES = ("3DUI20", "H20")
COLORS = (BLUE, TEAL)
SCOPES = ("Whole season", "V6", "V12", "R2")
CORR = "mean_abs_r_test"
DELTA = "delta_mean_abs_r_test"
N_SPLITS = 100


def style_axes(ax, grid_axis):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#454545")
    ax.tick_params(length=3, width=0.65, color="#515151", labelcolor=INK)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, lw=0.55, color=GRID)


def paired_panel(ax, paired):
    values = [paired.loc[paired["scope"].eq(scope), DELTA].to_numpy() for scope in SCOPES]
    ax.axvspan(2.55, 3.45, color="#F2F6FA", linewidth=0, zorder=0)
    ax.boxplot(values, widths=0.43, patch_artist=True, showmeans=True,
               boxprops={"facecolor": "#E4EDF9", "edgecolor": BLUE, "linewidth": 1.1},
               whiskerprops={"color": BLUE, "linewidth": 0.9},
               capprops={"color": BLUE, "linewidth": 0.9},
               medianprops={"color": BLUE, "linewidth": 1.3},
               meanprops={"marker": "D", "markerfacecolor": BLUE, "markeredgecolor": "white", "markersize": 5},
               flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": BLUE,
                           "markersize": 3.3, "markeredgewidth": 0.65})
    size = max(float(np.abs(np.concatenate(values)).max()), 0.10)
    limit = np.ceil((size + 0.03) / 0.05) * 0.05
    ax.set(ylim=(-limit, limit), ylabel="Difference in mean |r|\n(3DUI − height-layer means)")
    ax.axhline(0, color="#515151", lw=0.8, linestyle="--")
    ax.set_xticks(np.arange(1, len(SCOPES) + 1),
                  [f"{scope}\n{(value > 0).sum()}/{N_SPLITS}" for scope, value in zip(SCOPES, values)])
    ax.get_xticklabels()[2].set_fontweight("bold")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_title("Paired differences across splits", pad=10)
    style_axes(ax, "y")
