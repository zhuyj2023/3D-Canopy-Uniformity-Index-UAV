"""Recalculate manuscript text results from archived measurements and holdout records."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "manuscript_support"
NESTED = ROOT / "results" / "01_fig4_fig5_trait_prediction" / "03_nested_feature_selection"
CGI_WEIGHTS = ROOT / "results" / "02_cgi_and_spatial_features" / "02_cgi" / "CGI_weights.csv"
SHARED_STAGES = ("V12", "R2")
ALL_STAGES = ("V6", *SHARED_STAGES)
TARGETS = ("AGB", "PNC", "LCC", "yield")
MEMBERS = ("ideal", "greedy_x", "greedy_xy", "qbc", "irdm")
RANKING_RULES = (
    "3D_unique_stage", "3D_raw_stage", "3D_plot_weight_stage", "3D_unique_pooled",
    "3D_raw_pooled", "3D_plot_weight_pooled", "3D_unique_whole", "3D_query_weight_whole",
)
EARLIER_2D = "B_2D_direct20"


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def verify_keys(rows, keys, expected_count):
    if len(rows) != expected_count or rows.duplicated(keys).any():
        raise ValueError(f"Expected {expected_count} unique records for {keys}.")


def verify_splits(rows, groups, n_splits):
    verify_keys(rows, [*groups, "split"], rows.groupby(groups).ngroups * n_splits)
    expected = set(range(1, n_splits + 1))
    if set(rows["split"]) != expected:
        raise ValueError(f"Expected all split identifiers 1–{n_splits}.")


def corrected_interval(differences):
    n = len(differences)
    mean = differences.mean()
    half_width = t.ppf(0.975, n - 1) * differences.std(ddof=1) * np.sqrt(1 / n + 17 / 39)
    return mean, mean - half_width, mean + half_width


def score_holdouts(rows, groups, n_per_split):
    rows = rows.assign(squared_error=(rows.actual - rows.predicted) ** 2)
    grouped = rows.groupby(groups, sort=True)
    count = grouped.size()
    if not count.eq(n_per_split).all():
        raise ValueError(f"Expected {n_per_split} observations in each evaluation group.")
    squared_error = grouped.squared_error.sum()
    total_sum_squares = grouped.actual.var(ddof=0) * count
    return pd.DataFrame({
        "R2": 1 - squared_error / total_sum_squares,
        "RMSE": np.sqrt(squared_error / count),
    }).reset_index()


def point_support_summary():
    extents = read(INPUT / "point_extents.csv")
    manifest = read(ROOT / "data" / "原始融合点云清单.csv")
    verify_keys(extents, ["path"], 168)
    source_keys = ["path", "sha256"]
    joined = extents.merge(manifest[[*source_keys, "rows"]], on=source_keys, validate="one_to_one")
    if len(joined) != 168 or not joined.n_points.eq(joined.rows).all():
        raise ValueError("Point extents and counts must match the fused point archive manifest.")
    area = (joined.x_max_m - joined.x_min_m) * (joined.y_max_m - joined.y_min_m)
    if not np.isfinite(area).all() or not area.gt(0).all():
        raise ValueError("Each fused point cloud must have a finite positive horizontal extent.")
    count = int(joined.n_points.sum())
    density = (joined.n_points / area).median()
    if count != 23_644_690 or round(density) != 5141:
        raise ValueError("Point count or median density differs from the manuscript.")
    return pd.DataFrame([{"n_plot_stage_clouds": len(joined), "n_points": count,
                          "median_points_per_m2": density}])


def annual_fields(data):
    results = []
    for year, n_plots in ((2021, 48), (2022, 56)):
        rows = pd.read_csv(data / f"{year}全年.csv", usecols=["N", "V", "S", *TARGETS],
                           float_precision="round_trip")
        verify_keys(rows, ["N", "V", "S"], 3 * n_plots)
        by_plot = rows.groupby(["N", "V"])
        if not by_plot.size().eq(3).all() or not by_plot["yield"].nunique().eq(1).all():
            raise ValueError(f"{year}: expected three stage records and one harvest yield per plot.")
        values = [(target, "pooled_stages", rows[target]) for target in TARGETS if target != "yield"]
        values.append(("yield", "one_harvest_per_plot", by_plot["yield"].first()))
        if year == 2022:
            values.append(("AGB", "V6", rows.loc[rows.S.eq("V6"), "AGB"]))
        results.extend({"year": year, "target": target, "scope": scope, "n": len(observations),
                        "mean": observations.mean(), "sample_SD": observations.std(ddof=1),
                        "min": observations.min(), "max": observations.max()}
                       for target, scope, observations in values)
    summary = pd.DataFrame(results)
    means = summary.pivot(index=["target", "scope"], columns="year", values="mean")
    np.testing.assert_array_equal(means.loc[
        [("AGB", "pooled_stages"), ("PNC", "pooled_stages"), ("LCC", "pooled_stages"),
         ("yield", "one_harvest_per_plot")]].round(2),
        [[6297.64, 5173.61], [1.55, 1.64], [84.16, 41.90], [11296.06, 11638.54]])
    deviations = summary.pivot(index=["target", "scope"], columns="year", values="sample_SD")
    np.testing.assert_array_equal(deviations.loc[
        [("AGB", "pooled_stages"), ("yield", "one_harvest_per_plot")]].round(2),
        [[3135.03, 5109.97], [1438.29, 2140.51]])
    ranges = (summary.loc[summary.scope.ne("V6")].groupby("target")
              .agg(lower=("min", "min"), upper=("max", "max")).loc[list(TARGETS)])
    np.testing.assert_array_equal(ranges.round(2), [[282.59, 16360.78], [.55, 2.71],
                                                     [18.58, 115.58], [5520.41, 16299.06]])
    np.testing.assert_equal(round(means.loc[("AGB", "V6"), 2022]), 668)
    return summary


def matched_spad():
    rows = read(INPUT / "shared_stage_spad.csv")
    rows["N"] = rows.N.astype(str).str.removeprefix("N").astype(int)
    keys = ["S", "N", "V"]
    verify_keys(rows, ["year", *keys], 208)
    matched = rows.pivot(index=keys, columns="year", values="SPAD").dropna().reset_index()
    summary = matched.groupby("S").agg(n_matches=("V", "size"), SPAD_2021=(2021, "mean"),
                                        SPAD_2022=(2022, "mean")).loc[list(SHARED_STAGES)]
    np.testing.assert_array_equal(summary.n_matches, [48, 48])
    np.testing.assert_array_equal(summary[["SPAD_2021", "SPAD_2022"]].round(2),
                                  [[59.05, 45.29], [61.84, 51.38]])
    return summary.reset_index()


def shared_stage_eal():
    rows = read(INPUT / "shared_stage_trait_predictions.csv.gz")
    keys = ["split", "target", "Plot_ID", "S"]
    verify_keys(rows, [*keys, "mode"], 27200)
    common = rows.pivot(index=keys, columns="mode", values="actual")
    if not common.full.eq(common.stage_matched).all():
        raise ValueError("Shared-stage EAL forecasts must be evaluated on the same observations.")
    traits = rows.loc[rows.target.ne("yield")]
    yield_rows = rows.loc[rows.target.eq("yield")]
    groups = ["split", "mode", "target"]
    plot_yield = yield_rows.groupby([*groups, "Plot_ID"], as_index=False)[["actual", "predicted"]].mean()
    scores = pd.concat([
        score_holdouts(traits, groups, 34),
        score_holdouts(plot_yield, groups, 17),
    ], ignore_index=True)
    verify_splits(scores, ["mode", "target"], 100)
    wide = scores.pivot(index=["target", "split"], columns="mode", values="R2")
    result = []
    for target, pair in wide.groupby(level="target"):
        mean, lower, upper = corrected_interval(pair.stage_matched - pair.full)
        result.append({
            "target": target, "n_splits": len(pair), "all_stages_R2": pair.full.mean(),
            "shared_stages_R2": pair.stage_matched.mean(), "delta_R2": mean,
            "delta_low95_R2": lower, "delta_high95_R2": upper,
        })
    summary = pd.DataFrame(result).set_index("target").loc[list(TARGETS)]
    np.testing.assert_array_equal(summary[["all_stages_R2", "shared_stages_R2"]].round(3),
                                  [[.885, .828], [.444, .510], [.538, .618], [.347, .555]])
    np.testing.assert_array_equal(summary.loc["yield", ["delta_R2", "delta_low95_R2",
                                                         "delta_high95_R2"]].round(3),
                                  [.208, .081, .336])
    return summary.reset_index()


def member_weights(nested):
    rows = read(nested / "member_weights.csv")
    weights = rows.loc[rows.feature_set.eq("VI+TI") & rows.target.eq("yield") & rows.selected]
    verify_splits(weights, ["member"], 100)
    np.testing.assert_allclose(weights.groupby("split").weight.sum(), 1, rtol=0, atol=1e-12)
    summary = weights.groupby("member").agg(n_splits=("split", "size"), median_weight=("weight", "median"),
                                            median_training_RMSE=("training_RMSE", "median"))
    summary = summary.loc[list(MEMBERS)]
    np.testing.assert_array_equal(summary.median_weight.round(4), [.1955, .1946, .1985, .2105, .1967])
    np.testing.assert_array_equal(summary.median_training_RMSE.agg(["min", "max"]).round(2), [449.45, 495.49])
    return summary.reset_index()


def overall_eal(nested):
    rows = read(nested / "fig4_nested_summary.csv")
    verify_keys(rows, ["method", "target", "feature_set"], rows.method.nunique() * 12)
    if not rows.n_splits.eq(100).all():
        raise ValueError("Each Figure 4 mean must use all 100 outer splits.")
    summary = rows.groupby("method").agg(n_target_feature_combinations=("R2_mean", "size"),
                                         overall_mean_R2=("R2_mean", "mean"))
    reported = summary.loc[["EAL_full", "EAL_FS", "irdm", "random_50"], "overall_mean_R2"]
    np.testing.assert_array_equal(reported.round(3), [.681, .665, .602, .638])
    return summary.reset_index()


def cgi_weight_summary(path):
    weights = read(path)
    weights = weights.loc[weights.CGI.eq("CGI3")]
    verify_splits(weights, ["trait"], 100)
    magnitude = weights.assign(magnitude=weights.weight.abs()).groupby("split").magnitude.sum()
    np.testing.assert_array_equal(magnitude.index[magnitude.eq(0)], [46])
    np.testing.assert_allclose(magnitude.drop(46), 1, rtol=0, atol=1e-12)
    summary = weights.groupby("trait").agg(n_splits=("split", "size"), median_signed_weight=("weight", "median"))
    summary = summary.loc[["AGB", "PNC", "LCC"]]
    np.testing.assert_allclose(summary.median_signed_weight, [.0404592848, .3942799534, .5634958516],
                               rtol=0, atol=5e-10)
    return summary.reset_index()


def budget_matched_random(nested):
    rows = read(nested / "full_feature_random_comparison_by_split.csv")
    rows = rows.loc[rows.feature_set.eq("VI+TI") & rows.random_method.eq("random_budget_matched")]
    verify_splits(rows, ["target"], 100)
    result = []
    for target, pair in rows.groupby("target"):
        mean, lower, upper = corrected_interval(pair.R2_EAL - pair.R2_random)
        result.append({
            "target": target, "n_splits": len(pair), "EAL_mean_R2": pair.R2_EAL.mean(),
            "matched_random_mean_R2": pair.R2_random.mean(), "delta_R2": mean,
            "delta_low95_R2": lower, "delta_high95_R2": upper,
        })
    summary = pd.DataFrame(result).set_index("target").loc[list(TARGETS)]
    np.testing.assert_array_equal(summary[["EAL_mean_R2", "matched_random_mean_R2"]].round(3),
                                  [[.951, .948], [.775, .754], [.686, .664], [.453, .399]])
    if not (summary.delta_low95_R2.lt(0) & summary.delta_high95_R2.gt(0)).all():
        raise ValueError("The matched-random intervals must contain zero for the four targets.")
    return summary.reset_index()


def ranking_and_whole_plot_2d():
    rows = read(INPUT / "ranking_rule_and_whole_plot_2d_predictions.csv.gz")
    verify_keys(rows, ["split", "model", "Plot_ID", "preset"], 45900)
    if set(rows.model) != {*RANKING_RULES, EARLIER_2D} or set(rows.preset) != set(ALL_STAGES):
        raise ValueError("Expected eight 3DUI ranking rules and the earlier whole-plot 2D comparison.")
    holdouts = rows.pivot(index=["split", "Plot_ID", "preset"], columns="model", values="observed")
    if not np.isclose(holdouts.to_numpy(), holdouts[[EARLIER_2D]].to_numpy(), atol=1e-9, rtol=0).all():
        raise ValueError("The nine configurations must share the same observed yields and test rows.")
    rows = rows.rename(columns={"observed": "actual"})
    plots = rows.groupby(["split", "model", "Plot_ID"], as_index=False)[["actual", "predicted"]].mean()
    scores = score_holdouts(plots, ["split", "model"], 17)
    verify_splits(scores, ["model"], 100)
    summary = scores.groupby("model").agg(n_splits=("split", "size"), mean_R2=("R2", "mean"),
                                           mean_RMSE=("RMSE", "mean"))
    ranking = summary.loc[list(RANKING_RULES)]
    np.testing.assert_array_equal(ranking.mean_R2.agg(["min", "max"]).round(4), [.5799, .5903])
    whole_plot = summary.loc[[EARLIER_2D]]
    np.testing.assert_array_equal(whole_plot[["mean_R2", "mean_RMSE"]].round({"mean_R2": 4, "mean_RMSE": 2}),
                                  [[.6046, 1256.79]])
    return ranking.reset_index(), whole_plot.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual-data", type=Path, default=ROOT / "data")
    parser.add_argument("--nested-results", type=Path, default=NESTED)
    parser.add_argument("--cgi-weights", type=Path, default=CGI_WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "manuscript_support")
    args = parser.parse_args()
    ranking, earlier_2d = ranking_and_whole_plot_2d()
    outputs = {
        "point_support_density": point_support_summary(),
        "annual_field_statistics": annual_fields(args.annual_data),
        "matched_spad": matched_spad(),
        "shared_stage_eal": shared_stage_eal(),
        "overall_eal": overall_eal(args.nested_results),
        "yield_eal_fs_member_weights": member_weights(args.nested_results),
        "budget_matched_random": budget_matched_random(args.nested_results),
        "cgi_median_weights": cgi_weight_summary(args.cgi_weights),
        "ranking_rule_sensitivity": ranking,
        "earlier_whole_plot_2d": earlier_2d,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        rows.to_csv(args.output / f"{name}.csv", index=False)
    print(f"Verified {len(outputs)} manuscript text result tables in {args.output}.")


if __name__ == "__main__":
    main()
