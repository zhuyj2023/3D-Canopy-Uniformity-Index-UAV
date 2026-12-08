"""Draw the original Figure 4 layout for the three feature sets and four targets."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


FEATURES = ["VI", "TI", "VI+TI"]
TARGETS = {"AGB": "AGB", "PNC": "PNC", "LCC": "LCC", "yield": "Yield"}
METHODS = {
    "ideal": "Ideal",
    "greedy_x": "Greedy-X",
    "greedy_xy": "Greedy-XY",
    "qbc": "QBC",
    "irdm": "IRDM",
    "EAL_full": "EAL",
    "EAL_FS": "EAL+FS",
}
RANDOM_METHODS = {"random_50": "Random (50)", **METHODS}
INK = "#17181b"
EDGE = "#303136"
RED = "#D82129"
BLUE = "#9DC5DE"
BLUE_EDGE = "#5D88A8"
LINE_COLORS = {"AGB": "#0868D8", "PNC": "#FF7F0E", "LCC": "#A732E3", "yield": "#9B402A"}


def read_results(source, methods=METHODS):
    columns = ["target", "method", "feature_set"]
    domain = pd.MultiIndex.from_product([TARGETS, methods, FEATURES], names=columns)
    data = pd.read_csv(source, float_precision="round_trip")
    data = data.loc[data["target"].isin(TARGETS) & data["method"].isin(methods)
                    & data["feature_set"].isin(FEATURES)].set_index(columns)
    if not data.index.is_unique or set(data.index) != set(domain):
        raise ValueError(f"Expected all {len(domain)} target, method, and feature-set combinations exactly once.")
    data = data.reindex(domain)
    expected = np.where(data.index.get_level_values("target") == "yield", 17, 51)
    if not data["n_splits"].eq(100).all() or not data["n_per_split"].eq(expected).all():
        raise ValueError("Expected 100 splits and 51 trait observations or 17 yield values per split.")
    if not np.isfinite(data["R2_mean"]).all():
        raise ValueError("Figure 4 requires finite R² values.")
    return data["R2_mean"].unstack("feature_set").reindex(domain.droplevel("feature_set").unique(), columns=FEATURES)


def fmt(value):
    return f"{value:.2f}".replace("-", "−")


def heatmap(axis, values, methods, cmap, norm, label_size, cell_size):
    scores = values.to_numpy()
    image = axis.imshow(scores, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    axis.set_xticks(np.arange(len(FEATURES)), FEATURES, fontsize=label_size)
    axis.set_yticks(np.arange(len(values)), [methods[key] for key in values.index], fontsize=label_size)
    axis.tick_params(which="both", length=0, pad=4, labelcolor=INK)
    axis.set_xticks(np.arange(len(FEATURES) + 1) - .5, minor=True)
    axis.set_yticks(np.arange(len(values) + 1) - .5, minor=True)
    axis.grid(which="minor", color="white", linewidth=.65)
    for spine in axis.spines.values():
        spine.set_color(EDGE)
        spine.set_linewidth(.8)

    for (row, col), value in np.ndenumerate(scores):
        axis.text(col, row, fmt(value), color="white" if value >= .735 else INK,
                  ha="center", va="center", fontsize=cell_size)
    for col, value in enumerate(scores.max(axis=0)):
        for row in np.flatnonzero(scores[:, col] == value):
            axis.add_patch(Rectangle((col - .5, row - .5), 1, 1, fill=False,
                                     edgecolor=RED, linewidth=1.5, clip_on=False, zorder=4))
    return image


def mean_bars(axis, values, lower):
    axis.barh(np.arange(len(values)), values, height=.70, color=BLUE,
              edgecolor=BLUE_EDGE, linewidth=.65)
    axis.set_xlim(lower, 1.22)
    axis.set_xticks([-.5, 0, .5, 1] if lower <= -.5 else [0, .5, 1])
    axis.set_xlabel("Mean", fontsize=10, labelpad=2, color=INK)
    axis.tick_params(axis="x", labelsize=8, length=2.5, pad=2, colors=INK)
    axis.tick_params(axis="y", which="both", left=False, labelleft=False)
    for name in ("top", "left", "right"):
        axis.spines[name].set_visible(False)
    axis.spines["bottom"].set_linewidth(.8)
    if lower < 0:
        axis.axvline(0, color=EDGE, linewidth=.6)
    for row, score in enumerate(values):
        axis.text(max(0, score) + .025, row, fmt(score), fontsize=8.3,
                  va="center", ha="left", color=INK)


def panel(figure, data, methods, name, marker, x, y, cmap, norm, lower):
    heat = figure.add_axes([x, y, .153, .346])
    bars = figure.add_axes([x + .159, y, .054, .346], sharey=heat)
    figure.text(x - .057, y + .363, marker, fontsize=18, fontweight="bold", color=INK)
    heat.set_title(TARGETS[name], fontsize=16, pad=8, color=INK)
    this = data.loc[name]
    image = heatmap(heat, this, methods, cmap, norm, 9.5, 10.3)
    mean_bars(bars, this.mean(axis=1).to_numpy(), lower)
    return image


def summary(figure, data, methods, x, y, cmap, norm):
    grouped = data.groupby("method", sort=False).mean().reindex(methods)
    axis = figure.add_axes([x, y + .214, .232, .132])
    figure.text(x - .057, y + .363, "e", fontsize=18, fontweight="bold", color=INK)
    axis.set_title("Mean R² across four targets", fontsize=12.5, pad=6, color=INK)
    heatmap(axis, grouped, methods, cmap, norm, 8.6, 9.0)

    rank = figure.add_axes([x, y, .099, .149])
    averages = grouped.mean(axis=1).sort_values(ascending=False, kind="stable")
    rows = np.arange(len(averages))
    rank.barh(rows, averages, height=.61, color="#438DB8")
    rank.set_yticks(rows, [methods[key] for key in averages.index], fontsize=7.5)
    rank.invert_yaxis()
    rank.set_title("Method ranking", fontsize=10.8, pad=5, color=INK)
    rank.set_xlabel("Overall mean R²", fontsize=8.4, labelpad=2)
    rank.set_xlim(min(0, float(averages.min()) - .1), min(1.15, float(averages.max()) + .18))
    for row, value in enumerate(averages):
        rank.text(max(0, value) + .017, row, fmt(value), fontsize=7.4,
                  va="center", ha="left", color=INK)

    feature = figure.add_axes([x + .140, y, .078, .149])
    target_means = data.groupby("target", sort=False).mean().reindex(TARGETS)
    values = target_means.to_numpy()
    ymin = min(.35, .1 * np.floor(10 * float(values.min())) - .03)
    for key, mean in target_means.iterrows():
        feature.plot(np.arange(len(FEATURES)), mean, "-o", color=LINE_COLORS[key],
                     lw=1.25, markersize=3.5, label=TARGETS[key])
    feature.set_ylim(ymin, 1.0)
    feature.set_xlim(-.13, 2.13)
    feature.set_xticks(np.arange(len(FEATURES)), FEATURES, fontsize=7.3)
    feature.set_ylabel("Mean R²", fontsize=8.3, labelpad=2)
    feature.set_title("Feature-set performance", fontsize=10.8, pad=5, color=INK)
    feature.legend(loc="center left", bbox_to_anchor=(1.01, .52), frameon=False,
                   borderaxespad=0, fontsize=7.2, handlelength=1.15, handletextpad=.4)
    for small in (rank, feature):
        small.spines["top"].set_visible(False)
        small.spines["right"].set_visible(False)
        small.spines["bottom"].set_linewidth(.7)
        small.spines["left"].set_linewidth(.7)
        small.tick_params(axis="both", labelsize=7.3, length=2.3, pad=2, colors=INK)


def draw(data, destination, methods=METHODS):
    plt.rcParams.update({"font.family": "Times New Roman", "axes.unicode_minus": True, "svg.fonttype": "path"})
    figure = plt.figure(figsize=(12, 8.5), facecolor="white")
    cmap = plt.get_cmap("YlGnBu")
    norm = Normalize(vmin=.4, vmax=1, clip=True)
    smallest = float(data.mean(axis=1).min())
    lower = smallest - .15 if smallest < 0 else 0
    locations = ((.078, .585), (.392, .585), (.706, .585), (.175, .102))
    for key, marker, (x, y) in zip(TARGETS, "abcd", locations):
        image = panel(figure, data, methods, key, marker, x, y, cmap, norm, lower)
    summary(figure, data, methods, .608, .102, cmap, norm)
    color_axis = figure.add_axes([.951, .553, .014, .289])
    legend = figure.colorbar(image, cax=color_axis, orientation="vertical")
    ticks = [.4, .5, .6, .7, .8, .9, 1]
    legend.set_ticks(ticks, labels=[f"{k:.1f}" for k in ticks])
    legend.set_label("R²", size=11, rotation=270, labelpad=9)
    legend.ax.tick_params(labelsize=8.5, width=.65, length=3)
    legend.outline.set_linewidth(.7)
    note = ("Red outlines mark column maxima before rounding, including ties. "
            "Means are equally weighted. Values below 0.40 retain their numerical labels.")
    if "random_50" in methods:
        note = "Random (50) and EAL use the same full predictor set in each column.\n" + note
    figure.text(.079, .035, note, fontsize=8.2, color=INK, va="center")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for format in ("png", "svg"):
        figure.savefig(destination.with_suffix(f".{format}"), dpi=300)
    plt.close(figure)
