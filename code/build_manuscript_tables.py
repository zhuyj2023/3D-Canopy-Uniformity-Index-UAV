"""Reproduce Tables 1–8 of the 2026-12-07 revised maize manuscript."""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median


HERE = Path(__file__).resolve().parent.parent
NESTED = Path("results/01_fig4_fig5_trait_prediction/03_nested_feature_selection")
DEFAULT_YIELD_SUMMARY = Path("results/04_fig7_yield_prediction/01_model_results/main_summary.csv")
REFERENCES = Path("data/manuscript_table_references")
TABLE_NAMES = (
    "table1_sensor_specifications.csv",
    "table2_vegetation_and_texture_indices.csv",
    "table3_height_and_whole_point_statistics.csv",
    "table4_3d_texture_and_fixed_3dui.csv",
    "table5_individual_versus_ensemble.csv",
    "table6_stage_specific_performance.csv",
    "table7_selected_feature_counts.csv",
    "table8_whole_season_yield_prediction.csv",
)
TRAIT_UNITS = {"AGB": "kg/ha", "LCC": "μg/cm²", "PNC": "%", "yield": "kg/ha"}
STRATEGY_LABELS = {
    "ideal": "Ideal",
    "greedy_x": "Greedy-X",
    "greedy_xy": "Greedy-XY",
    "qbc": "QBC",
    "irdm": "IRDM",
}
MODEL_LABELS = (
    "Direct forecast",
    "RF baseline",
    "RF + CGI",
    "RF + LiDAR geometry",
    "RF + height-layer means",
    "RF + matched 2D GLCM",
    "RF + 3DUI",
)
SPLITS = set(range(1, 101))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def read_records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def assert_splits(rows, key):
    split_ids = [int(row["split"]) for row in rows]
    if len(split_ids) != len(SPLITS) or set(split_ids) != SPLITS:
        raise ValueError(f"{key} must contain one record for every split from 1 to 100")


def index_scores(path):
    groups = defaultdict(list)
    for row in read_records(path):
        if row["feature_set"] == "VI+TI":
            groups[row["target"], row["scope"], row["method"]].append(row)
    result = {}
    for key, group in groups.items():
        assert_splits(group, key)
        target, scope, _ = key
        n = 51 if scope == "pooled_stages" and target != "yield" else 17
        if {int(row["n"]) for row in group} != {n}:
            raise ValueError(f"{key} must contain scores from {n} held-out observations per split")
        result[key] = tuple(fmean(float(row[metric]) for row in group) for metric in ("R2", "RMSE"))
    return result


def fmt(number, precision=2):
    return f"{number:.{precision}f}".replace("-", "−")


def whole_scope(target):
    return "plot_once" if target == "yield" else "pooled_stages"


def table5(scores):
    rows = [("Target (RMSE unit)", "Individual AL", "R²", "RMSE", "Ensemble", "R²", "RMSE")]
    for target, unit in TRAIT_UNITS.items():
        scope = whole_scope(target)
        winner = max(STRATEGY_LABELS, key=lambda method: scores[target, scope, method][0])
        individual_r2, individual_rmse = scores[target, scope, winner]
        ensemble_r2, ensemble_rmse = scores[target, scope, "EAL_full"]
        rows.append(
            (f"{'Yield' if target == 'yield' else target} ({unit})", STRATEGY_LABELS[winner],
             fmt(individual_r2), fmt(individual_rmse), "EAL", fmt(ensemble_r2), fmt(ensemble_rmse))
        )
    return rows


def table6(scores):
    rows = [("Target", "Stage", "EAL+FS R²", "EAL+FS RMSE", "Direct R²", "Direct RMSE")]
    for target in TRAIT_UNITS:
        for stage in ("V6", "V12", "R2"):
            ensemble = scores[target, stage, "EAL_FS"]
            direct = scores[target, stage, "direct_transfer"]
            rows.append(("Yield" if target == "yield" else target, stage, *(fmt(value) for value in (*ensemble, *direct))))
    return rows


def table7(scores, path):
    groups = defaultdict(list)
    for row in read_records(path):
        if row["feature_set"] == "VI+TI":
            groups[row["target"]].append(row)
    rows = [("Target", "Selected features, median [range]", "EAL+FS R²", "Full-feature EAL R²")]
    for target in TRAIT_UNITS:
        group = groups[target]
        assert_splits(group, ("selected_counts", target))
        actual = [int(row["n_features"]) for row in group]
        count = f"{median(actual):g} [{min(actual)}–{max(actual)}]"
        scope = whole_scope(target)
        rows.append(("Yield" if target == "yield" else target, count,
                     fmt(scores[target, scope, "EAL_FS"][0]), fmt(scores[target, scope, "EAL_full"][0])))
    return rows


def table8(path):
    rows = [("Configuration", "Mean R²\n100 splits", "Mean RMSE\n(kg/ha)",
             "Pooled R²\n56 plots", "Pooled RMSE\n(kg/ha)")]
    records = read_records(path)
    if len(records) != len(MODEL_LABELS) or {row.get("label") for row in records} != set(MODEL_LABELS):
        raise ValueError(f"{path} must contain the full-precision seasonal summary of all seven final yield models")
    results = {row["label"]: row for row in records}
    fields = ("mean_R2", "mean_RMSE", "pooled56_R2", "pooled56_RMSE")
    for model in MODEL_LABELS:
        row = results[model]
        if int(float(row["n_splits"])) != 100 or int(float(row["pooled_plot_count"])) != 56:
            raise ValueError(f"{model} must use 100 splits and 56 pooled holdout plots")
        rows.append((model, *(fmt(float(row[field]), precision) for field, precision in zip(fields, (4, 2, 4, 2), strict=True))))
    return rows


def verify_manuscript_rows(expected_path, actual):
    expected = read_csv(expected_path)
    actual = [list(row) for row in actual]
    if len(expected) != len(actual):
        raise ValueError(f"{expected_path.name}: expected {len(expected)} rows, found {len(actual)}")
    for index, (expected_row, actual_row) in enumerate(zip(expected, actual, strict=True), start=1):
        if expected_row != actual_row:
            raise ValueError(f"{expected_path.name}, row {index}: expected {expected_row}, found {actual_row}")


def build_tables(package_root, output, table8_summary, references_dir):
    nested = package_root / NESTED
    scores = index_scores(nested / "fig4_nested_scores_by_split.csv")
    tables = (
        table5(scores),
        table6(scores),
        table7(scores, nested / "selected_counts_by_split.csv"),
        table8(table8_summary),
    )
    for name, rows in zip(TABLE_NAMES[4:], tables, strict=True):
        verify_manuscript_rows(references_dir / name, rows)

    output.mkdir(parents=True, exist_ok=True)
    for name in TABLE_NAMES[:4]:
        shutil.copyfile(references_dir / name, output / name)
    for name, rows in zip(TABLE_NAMES[4:], tables, strict=True):
        write_csv(output / name, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, help="Destination for the eight manuscript tables")
    parser.add_argument("--table8-summary", type=Path, help="Full-precision seven-model summary from the yield replay")
    parser.add_argument("--references-dir", type=Path, default=HERE / REFERENCES)
    args = parser.parse_args()
    output = args.output or (args.package_root / "rebuilt" / "manuscript_tables")
    summary = args.table8_summary or args.package_root / DEFAULT_YIELD_SUMMARY
    build_tables(args.package_root, output, summary, args.references_dir)
    print(f"Wrote Tables 1–8 to {output}. Verified every data row in Tables 5–8 against the manuscript.")


if __name__ == "__main__":
    main()
