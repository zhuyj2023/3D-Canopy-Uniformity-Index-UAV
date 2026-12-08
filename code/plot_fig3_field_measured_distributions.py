"""Draw Figure 3 from the annual plot-stage field measurements."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from result_paths import ROOT


OUTPUT = ROOT / "figures" / "Fig3_field_measured_distributions"
PLOT_COUNTS = {2021: 48, 2022: 56}
COLORS = ("#0868d9", "#00a7a4")
EDGES = ("#263f99", "#15888a")
TRAITS = (
    ("AGB", "AGB", "kg/ha", (-400, 20000), np.arange(0, 20001, 4000)),
    ("LCC", "LCC", "μg/cm²", (10, 140), np.arange(20, 141, 20)),
    ("PNC", "PNC", "%", (0.45, 3.0), np.arange(0.5, 3.01, 0.5)),
    ("yield", "Yield", "kg/ha", (4800, 20000), np.arange(5000, 20001, 2500)),
)


def read_measurements():
    data = {}
    for year, plot_count in PLOT_COUNTS.items():
        raw = pd.read_csv(ROOT / "data" / f"{year}全年.csv",
                          usecols=["N", "V", "S", "AGB", "LCC", "PNC", "yield"])
        by_plot = raw.groupby(["N", "V"], sort=False, observed=True)
        if (raw.duplicated(["N", "V", "S"]).any()
                or by_plot.ngroups != plot_count
                or len(raw) != 3 * plot_count
                or not by_plot.size().eq(3).all()
                or not by_plot["yield"].nunique().eq(1).all()
                or not np.isfinite(raw[["AGB", "LCC", "PNC", "yield"]]).all().all()):
            raise ValueError(f"{year}: expected three stages and one harvest yield per plot.")
        data[year] = {trait: raw[trait].to_numpy() for trait in ("AGB", "LCC", "PNC")}
        data[year]["yield"] = by_plot["yield"].first().to_numpy()
    return data


def draw(data, destination):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "axes.linewidth": .8,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "savefig.facecolor": "white",
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.subplots_adjust(left=.10, right=.97, bottom=.13, top=.91, wspace=.30, hspace=.45)
    rng = np.random.default_rng(20261109)
    years = list(PLOT_COUNTS)
    for ax, label, (key, title, unit, limits, ticks) in zip(axes.flat, "abcd", TRAITS):
        for position, year, color, edge in zip((1, 2), years, COLORS, EDGES):
            values = data[year][key]
            ax.boxplot([values], positions=[position], widths=.55, whis=1.5, showfliers=False,
                       patch_artist=True, boxprops={"facecolor": to_rgba(color, .18), "edgecolor": edge},
                       medianprops={"color": edge, "linewidth": 1.25},
                       whiskerprops={"color": "#333333", "linewidth": .9},
                       capprops={"color": "#333333", "linewidth": .9}, zorder=2)
            jitter = np.clip(rng.normal(0, .042, len(values)), -.115, .115)
            ax.scatter(position + jitter, values, s=5.6, color=color, alpha=.87, linewidths=0, zorder=3)
        ax.set(xlim=(.45, 2.55), ylim=limits, yticks=ticks, xticks=[1, 2],
               xticklabels=[str(year) for year in years], ylabel=f"{title} ({unit})")
        ax.set_title(title, pad=10)
        ax.text(-.16, 1.055, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#555555")
        ax.tick_params(length=3, width=.7, color="#555555")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if key == "PNC" else "%.0f"))
    fig.legend(handles=[Patch(facecolor=c, edgecolor=c, label=str(y)) for y, c in zip(years, COLORS)],
               loc="lower center", bbox_to_anchor=(.53, .02), ncol=2, frameon=False, fontsize=12,
               handlelength=1.15, handleheight=.9)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(destination.with_suffix(suffix), dpi=300,
                    metadata={"Date": None} if suffix == ".svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    draw(read_measurements(), OUTPUT)
