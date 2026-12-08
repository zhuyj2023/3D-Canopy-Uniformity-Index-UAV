"""Refit Figure 4 reference models with the archived development-only query IDs."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Limit each worker to one BLAS thread when running many forests concurrently.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import nested_fig45_acquisition as acquisition
import trait_models as tm
from result_paths import REFERENCE_MODELS

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


REFERENCE = acquisition.BRANCH_RESULTS / "fig4_scores_by_split.csv"
OUT = tm.ROOT / "rebuilt" / REFERENCE_MODELS.relative_to(tm.ROOT)
KEYS = ["feature_set", "split", "target", "method"]
MEASURES = ["R2", "RMSE", "nRMSE_percent"]
RANDOM_ARMS = ("random_50", "random_budget_matched")
FITTED_ARMS = ("EAL_FS", "EAL_full", *RANDOM_ARMS)
FULL_FEATURE_ARMS = {"EAL_full", *RANDOM_ARMS}
_INPUTS = None


def design(source, features, target, scaler):
    x = scaler.transform(source[list(features)].to_numpy())
    return {"features": list(features), "X": x, "y": source[target].to_numpy(), "scaler": scaler}


def verify_matched_queries(queries):
    group = ["feature_set", "split", "target"]
    keys = [*group, "member"]
    active = queries.loc[queries.arm.eq("EAL_FS"), [*keys, "Plot_ID", "S"]].copy()
    random = queries.loc[queries.arm.eq("random_budget_matched"), [*keys, "Plot_ID", "S"]].copy()
    for arm in (active, random):
        arm["query_order"] = arm.groupby(keys, sort=False).cumcount()
    paired = active.merge(random, on=[*keys, "query_order"], suffixes=("_active", "_random"), validate="one_to_one")
    expected = len(acquisition.BRANCH_FIELDS) * len(acquisition.SPLITS) * len(tm.TARGETS) * len(tm.METHODS) * tm.BUDGET
    if len(paired) != expected or len(paired) != len(active) or len(paired) != len(random):
        raise ValueError("Incomplete active and budget-matched query pairs.")
    if not paired.S_active.eq(paired.S_random).all():
        raise ValueError("Budget-matched random queries must preserve each selected stage.")
    plot_keys = ["Plot_ID_active", "Plot_ID_random"]
    replacements = paired[[*group, *plot_keys]].drop_duplicates()
    if any(replacements.duplicated([*group, plot]).any() for plot in plot_keys):
        raise ValueError("The matched random queries require a one-to-one development-plot mapping.")
    return len(paired)


def load_inputs():
    source, target = (tm.read_features(tm.DATA / f"{year}全年.csv") for year in (2021, 2022))
    manifest = pd.read_csv(tm.DATA / "outer_splits.csv")
    _, screened = acquisition.load_query_sets(source, target, manifest)
    joint = pd.read_csv(acquisition.JOINT_RESULTS / "outer_active_and_random_queries.csv")
    joint = joint.loc[joint["mode"].eq("full")].assign(feature_set="VI+TI")
    joint["arm"] = joint.arm.replace({"EAL": "EAL_FS"})
    standalone = pd.read_csv(acquisition.BRANCH_RESULTS / "new_branch_queries.csv.gz")
    queries = pd.concat([joint, standalone], ignore_index=True)
    row_keys = ["source_row", "Plot_ID", "S"]
    checked = queries.merge(manifest, on=["split", "Plot_ID"], validate="many_to_one")
    checked = checked.merge(target[row_keys], on=row_keys, validate="many_to_one")
    if len(checked) != len(queries) or not checked.partition.eq("train").all():
        raise ValueError("A reference acquisition falls outside its development partition.")
    grouped = queries.groupby(["feature_set", "split", "target", "arm", "member"], sort=False).source_row
    if not grouped.agg(["size", "nunique"]).eq(tm.BUDGET).all().all():
        raise ValueError("Reference arms require 50 records per ensemble member.")
    verified_pairs = verify_matched_queries(queries)
    fixed = grouped.agg(list).to_dict()
    partitions = {int(split): rows.set_index("Plot_ID").partition for split, rows in manifest.groupby("split")}
    designs = {}
    for branch, fields in acquisition.BRANCH_FIELDS.items():
        scaler = StandardScaler().fit(source[list(fields)].to_numpy())
        designs[branch] = {}
        for name, selected in screened[branch].items():
            feature_design = design(source, selected["features"], name, selected["scaler"])
            feature_design["source_model"] = tm.forest(tm.SEED).fit(feature_design["X"], feature_design["y"])
            designs[branch][name] = (feature_design, design(source, fields, name, scaler))
    return (target, partitions, fixed, designs), verified_pairs


def initialize(inputs):
    global _INPUTS
    _INPUTS = inputs


def refit(task):
    branch, split, arms = task
    data, membership, acquisitions, designs = _INPUTS
    allocation = data.Plot_ID.map(membership[split])
    train = data.loc[allocation.eq("train")].reset_index(drop=True)
    test = data.loc[allocation.eq("test")].reset_index(drop=True)
    positions = {int(row): position for position, row in enumerate(train.source_row)}
    results = []
    for target, (screened, full) in designs[branch].items():
        seed = tm.SEED + 10000 * split + 100 * tm.TARGET_SEED_INDEX[target]
        x_screened = screened["scaler"].transform(test[screened["features"]].to_numpy())
        x_full = full["scaler"].transform(test[full["features"]].to_numpy())
        forecasts = {}
        if "EAL_FS" in arms:
            forecasts["direct_transfer"] = screened["source_model"].predict(x_screened)
        for arm in arms:
            archive_arm = "EAL_FS" if arm == "EAL_full" else arm
            methods = ("random",) if arm == "random_50" else tm.METHODS
            queries = {member: np.array([positions[row] for row in acquisitions[
                branch, split, target, archive_arm, member]], dtype=int) for member in methods}
            design, matrix = (full, x_full) if arm in FULL_FEATURE_ARMS else (screened, x_screened)
            estimates = tm.fit_ensemble(design, train, target, queries, seed)
            predictions = {name: model.predict(matrix) for name, model in estimates["members"].items()}
            if arm == "EAL_FS":
                forecasts.update(predictions)
            forecasts[arm] = sum(estimates["weights"][name] * values for name, values in predictions.items())
        base = test[["source_row", "Plot_ID", "S"]].assign(feature_set=branch, split=split, target=target,
                                                           actual=test[target].to_numpy())
        results.extend(base.assign(method=method, predicted=values) for method, values in forecasts.items())
    print(f"Refitted reference controls for {branch}, split {split:03d}", flush=True)
    return pd.concat(results, ignore_index=True)


def score(predictions):
    rows = []
    for key, estimate in predictions.groupby(KEYS):
        scopes = list(estimate.groupby("S"))
        if key[2] == "yield":
            scopes.append(("plot_once", estimate.groupby("Plot_ID")[["actual", "predicted"]].mean()))
        else:
            scopes.append(("pooled_stages", estimate))
        for scope, subset in scopes:
            rows.append(dict(zip(KEYS, key), scope=scope, **tm.metrics(subset.actual, subset.predicted)))
    return pd.DataFrame(rows)


def check(scores, splits):
    expected = pd.read_csv(REFERENCE, float_precision="round_trip")
    expected = expected.loc[expected.split.isin(splits) & ~expected.method.isin(RANDOM_ARMS)]
    scores = scores.loc[~scores.method.isin(RANDOM_ARMS)]
    merged = expected.merge(scores, on=[*KEYS, "scope", "n"], validate="one_to_one", suffixes=("_saved", ""))
    if len(merged) != len(expected) or len(merged) != len(scores):
        raise ValueError("Refitted and saved control scores have different groups.")
    np.testing.assert_allclose(merged[MEASURES], merged[[f"{name}_saved" for name in MEASURES]],
                               rtol=1e-11, atol=1e-9)


def replace_random_scores(random_scores, splits):
    archive = pd.read_csv(REFERENCE, float_precision="round_trip")
    archive = archive.loc[archive.split.isin(splits)].copy()
    index = [*KEYS, "scope", "n"]
    mask = archive.method.isin(RANDOM_ARMS)
    expected = pd.MultiIndex.from_frame(archive.loc[mask, index])
    calculated = random_scores.set_index(index, verify_integrity=True)
    if not expected.is_unique or set(expected) != set(calculated.index):
        raise ValueError("Matched full-feature random controls have an incomplete grid of scores.")
    archive.loc[mask, MEASURES] = calculated.loc[expected, MEASURES].to_numpy()
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--splits", type=int, nargs="+", default=acquisition.SPLITS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--random-only", action="store_true",
                        help="Refit both random controls and keep all other archived model scores.")
    args = parser.parse_args()
    splits = sorted(set(args.splits))
    if args.workers < 1 or not set(splits) <= set(acquisition.SPLITS):
        parser.error("Use a positive worker count and split IDs from 1 to 100")
    if args.output.resolve() == REFERENCE.parent.resolve():
        parser.error("Use a separate output directory to compare refit scores with the reference tables")
    inputs, verified_pairs = load_inputs()
    arms = RANDOM_ARMS if args.random_only else FITTED_ARMS
    tasks = [(branch, split, arms) for split in splits for branch in acquisition.BRANCH_FIELDS]
    if args.workers == 1:
        initialize(inputs)
        frames = list(map(refit, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), initializer=initialize,
                                 initargs=(inputs,)) as pool:
            frames = list(pool.map(refit, tasks))
    predictions = pd.concat(frames, ignore_index=True)
    if predictions.duplicated([*KEYS, "source_row"]).any():
        raise ValueError("Refitted control predictions are not unique within a holdout.")
    scores = score(predictions)
    random_predictions = predictions.loc[predictions.method.isin(RANDOM_ARMS)]
    expected_models = len(splits) * len(acquisition.BRANCH_FIELDS) * len(tm.TARGETS) * len(RANDOM_ARMS)
    counts = random_predictions.groupby(KEYS).agg(rows=("source_row", "size"), plots=("Plot_ID", "nunique"))
    if len(counts) != expected_models or not (counts.rows.eq(51) & counts.plots.eq(17)).all():
        raise ValueError("Each full-feature random control must predict all 17 held-out plots and three stages.")
    if args.random_only:
        scores = replace_random_scores(scores, splits)
    else:
        check(scores, splits)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.random_only:
        tm.as_csv(args.output / "reference_predictions.csv", predictions)
    tm.as_csv(args.output / "fig4_scores_by_split.csv", scores)
    path = args.output / "full_feature_random_predictions.csv.gz"
    tm.atomic_write(path, lambda temporary: random_predictions.to_csv(
        temporary, index=False, encoding="utf-8-sig", compression={"method": "gzip", "mtime": 0}))
    settings = {
        "full_feature_models": ["EAL_full", *RANDOM_ARMS],
        "fit_predictors": {branch: len(fields) for branch, fields in acquisition.BRANCH_FIELDS.items()},
        "acquisitions": "Archived random development-pool query IDs, 50 distinct plot-stage records per member",
        "random_methods": {"random_50": 1, "random_budget_matched": len(tm.METHODS)},
        "member_weights": "Normalized inverse training RMSE",
        "matched_random_validation": "One-to-one mapping of development plots preserving stage, query order, and within- and between-member overlap",
        "verified_matched_query_pairs": verified_pairs,
        "splits": splits,
        "development_plots_per_split": 39,
        "test_plots_per_split": 17,
        "heldout_predictions": len(random_predictions),
    }
    path = args.output / "full_feature_random_configuration.json"
    tm.atomic_write(path, lambda temporary: temporary.write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"))


if __name__ == "__main__":
    main()
