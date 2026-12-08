"""Reproduce Fig. 4–5 VI+TI EAL+FS and cross-fit its development-side inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import fit_fig4_fig5_al_training_selection as nested
import nested_fig45_acquisition as acquisition
import trait_models as tm
from result_paths import QUERY_RECORDS, UPSTREAM_MODELS


OUT = UPSTREAM_MODELS
OLD_PANEL = QUERY_RECORDS / "panel_predictions.csv"
LOCKED = tm.DATA / "outer_splits.csv"
PLOT_STAGE = ["source_row", "Plot_ID", "S"]
BRANCH = "VI+TI"
SPLITS = tuple(range(1, 101))
_INPUT = None


def bundle_path(output, split):
    return output / "models" / f"split_{split:03d}.joblib"


def panel_path(output, split):
    return output / "panels" / f"split_{split:03d}.csv"


def fingerprints(fig45_results):
    paths = [Path(__file__), Path(nested.__file__), Path(acquisition.__file__), Path(tm.__file__),
             tm.ROOT / "code" / "ideal.py", tm.DATA / "2021全年.csv", tm.DATA / "2022全年.csv",
             LOCKED, OLD_PANEL, acquisition.JOINT_QUERIES,
             acquisition.JOINT_RESULTS / "source_year_selected_feature_ranks.csv",
             acquisition.JOINT_RESULTS / "outer_active_and_random_queries.csv",
             acquisition.BRANCH_RESULTS / "new_branch_queries.csv.gz",
             acquisition.BRANCH_RESULTS / "new_branch_feature_selection.csv"]
    hashes = {path.relative_to(tm.ROOT).as_posix(): nested.sha256(path) for path in paths}
    for name in ("heldout_predictions.csv.gz", "outer_feature_ranks.csv", "selected_counts_by_split.csv"):
        hashes[f"fig45/{name}"] = nested.sha256(fig45_results / name)
    return hashes


def records(frame, expected_size):
    if len(frame) != expected_size * 3 or frame.Plot_ID.nunique() != expected_size:
        raise ValueError(f"Expected {expected_size} plots with three records each")
    if (not frame.groupby("Plot_ID").S.nunique().eq(3).all()
            or not frame.groupby("Plot_ID")["yield"].nunique().eq(1).all()):
        raise ValueError("Each plot requires three growth stages and one observed yield")


def group_folds(frame):
    for fold, (fit, valid) in enumerate(GroupKFold(n_splits=3).split(frame, groups=frame.Plot_ID), 1):
        yield fold, frame.iloc[fit].reset_index(drop=True), frame.iloc[valid].reset_index(drop=True)


def load_inputs(output, fig45_results):
    source, target = (tm.read_features(tm.DATA / f"{year}全年.csv") for year in (2021, 2022))
    records(source, 48)
    records(target, 56)
    manifest = pd.read_csv(LOCKED)
    outer_queries, designs = acquisition.load_query_sets(source, target, manifest)
    outer_queries = {(split, trait): rows for (split, branch, trait), rows in outer_queries.items()
                     if branch == BRANCH}
    counts = pd.read_csv(fig45_results / "selected_counts_by_split.csv").loc[lambda x: x.feature_set.eq(BRANCH)]
    ranks = pd.read_csv(fig45_results / "outer_feature_ranks.csv").loc[
        lambda x: x.feature_set.eq(BRANCH) & x.selected]
    rankings = {(int(split), name): rank.sort_values("rank").feature.tolist()
                for (split, name), rank in ranks.groupby(["split", "target"])}
    settings = {(int(row.split), row.target): (int(row.requested_count), int(row.n_features))
                for row in counts.itertuples(index=False)}
    predictions = pd.read_csv(fig45_results / "heldout_predictions.csv.gz", float_precision="round_trip").loc[
        lambda x: x.feature_set.eq(BRANCH) & x.selected]
    reference = {(int(split), name): frame.sort_values("source_row")
                 for (split, name), frame in predictions.groupby(["split", "target"])}
    keys = {(split, name) for split in SPLITS for name in tm.TARGETS}
    if any(set(values) != keys for values in (settings, rankings, reference, outer_queries)):
        raise ValueError("Incomplete VI+TI source analysis")
    for key, (requested, count) in settings.items():
        if requested not in tm.FEATURE_COUNTS or count != len(rankings[key]) or count > requested:
            raise ValueError(f"Selected count disagrees with archived ranking: {key}")
        if len(reference[key]) != 51 or reference[key].requested_count.unique().tolist() != [requested]:
            raise ValueError(f"Selected count disagrees with archived predictions: {key}")
    archived = pd.read_csv(OLD_PANEL, usecols=["split", *PLOT_STAGE, "partition", "inner_fold"])
    partitions = {int(split): rows.sort_values("source_row").reset_index(drop=True)
                  for split, rows in archived.groupby("split")}
    if set(partitions) != set(SPLITS):
        raise ValueError("Incomplete grouped partition archive")
    return output, source, target, partitions, outer_queries, designs, rankings, settings, reference


def initialize(inputs):
    global _INPUT
    _INPUT = inputs


def pick_positions(rows, available):
    positions = {int(row): i for i, row in enumerate(available.source_row)}
    return {method: np.array([positions[row] for row in rows[method]], dtype=int) for method in tm.METHODS}


def selected_bundle(source, train, evaluate, picked, features, requested, target, seed):
    raw = source[features].to_numpy()
    scaler = StandardScaler().fit(raw)
    design = dict(features=features, scaler=scaler, X=scaler.transform(raw), y=source[target].to_numpy())
    fit = tm.fit_ensemble(design, train, target, picked, seed)
    design_test = scaler.transform(evaluate[features].to_numpy())
    prediction = sum(fit["weights"][m] * fit["members"][m].predict(design_test) for m in tm.METHODS)
    fit["acquired_2022_rows"] = {m: train.iloc[idx].source_row.tolist() for m, idx in picked.items()}
    fit["training_plots_2022"] = sorted(train.Plot_ID.unique())
    fit["requested_count"] = requested
    return fit, prediction


def tune_for_crossfit(source, available, validation, design, target, seed, fold):
    """Select count on 26 plots with all labels of the prediction fold excluded."""
    estimates, trace = [], {}
    for subfold, train, tune in group_folds(available):
        n = train.Plot_ID.nunique()
        records(train, n)
        if n not in (17, 18) or tune.Plot_ID.nunique() != 26 - n:
            raise ValueError("Expected 17/18 nested-development plots and 9/8 nested-validation plots")
        if not set(train.Plot_ID).union(tune.Plot_ID).isdisjoint(validation.Plot_ID):
            raise ValueError("An out-of-fold target plot entered feature-count tuning")
        x = design["scaler"].transform(train[design["features"]].to_numpy())
        sub_seed = seed + 5000 + 10 * (3 * (fold - 1) + subfold)
        picked = tm.active_selections(x, train[target].to_numpy(), sub_seed)
        nested.audit_picked(picked, train, tune)
        ranking, _ = nested.make_ranking(source, train, picked, tm.FEATURES, target, sub_seed)
        prediction, _ = nested.predict_counts(source, train, tune, picked, ranking, target, sub_seed)
        estimates.append(prediction)
        trace[subfold] = {
            "validation_plots": sorted(tune.Plot_ID.unique()),
            "training_plots": sorted(train.Plot_ID.unique()),
            "acquired_2022_rows": {m: train.iloc[idx].source_row.tolist() for m, idx in picked.items()},
        }
    pool = pd.concat(estimates, ignore_index=True)
    rows = []
    for count, frame in pool.groupby("requested_count", sort=True):
        if len(frame) != 78 or frame.source_row.nunique() != 78:
            raise ValueError("Cross-fit tuning predictions must cover each development record once")
        data = nested.aggregate_yield(frame) if target == "yield" else frame
        rows.append(dict(requested_count=int(count), min_features=int(frame.n_features.min()),
                         max_features=int(frame.n_features.max()), **tm.metrics(data.actual, data.predicted)))
    best = min(rows, key=lambda row: (row["RMSE"], row["requested_count"]))["requested_count"]
    return best, [{**row, "selected": row["requested_count"] == best} for row in rows], trace


def run_split(split):
    output, source, target, partitions, outer_queries, designs, rankings, settings, reference = _INPUT
    panel = target[[*PLOT_STAGE, "N", "V", *tm.TARGETS]].merge(
        partitions[split], on=PLOT_STAGE, validate="one_to_one")
    if len(panel) != 168 or (panel.partition.eq("test") != panel.inner_fold.eq(0)).any():
        raise ValueError(f"Unexpected original panel for split {split}")
    by_row = panel.set_index("source_row")
    train = target.loc[target.source_row.map(by_row.partition).eq("train")].reset_index(drop=True)
    test = target.loc[target.source_row.map(by_row.partition).eq("test")].reset_index(drop=True)
    records(train, 39)
    records(test, 17)
    inner_archive = acquisition.load_joint_inner_queries(split)
    outer_models, inner_models, tuning = {}, {}, []
    tolerance = 0.0
    for name in tm.TARGETS:
        key = (split, name)
        seed = tm.SEED + 10000 * split + 100 * tm.TARGET_SEED_INDEX[name]
        requested, _ = settings[key]
        picked = pick_positions(outer_queries[key], train)
        nested.audit_picked(picked, train, test)
        model, predicted = selected_bundle(source, train, test, picked, rankings[key], requested, name, seed)
        observed = reference[key].set_index("source_row").reindex(test.source_row)
        np.testing.assert_allclose(predicted, observed.predicted.to_numpy(), atol=2e-9, rtol=0)
        tolerance = max(tolerance, float(np.max(np.abs(predicted - observed.predicted.to_numpy()))))
        by_row.loc[test.source_row, f"{name}_pred"] = predicted
        outer_models[name] = model
        for fold, available, validation in group_folds(train):
            records(available, 26)
            records(validation, 13)
            if not validation.source_row.map(by_row.inner_fold).eq(fold).all():
                raise ValueError(f"Cross-fitting fold disagrees with the original split: {split}/{fold}")
            best, scores, trace = tune_for_crossfit(source, available, validation, designs[BRANCH][name], name,
                                                   seed, fold)
            picked = acquisition.inner_query_sets(split, fold, BRANCH, name, available, designs, inner_archive)
            nested.audit_picked(picked, available, validation)
            inner_seed = seed + 10 * fold
            order, _ = nested.make_ranking(source, available, picked, tm.FEATURES, name, inner_seed)
            fit, predicted = selected_bundle(source, available, validation, picked, order[:best], best, name,
                                              inner_seed)
            fit["count_tuning_folds"] = trace
            inner_models.setdefault(fold, {})[name] = fit
            by_row.loc[validation.source_row, f"{name}_pred"] = predicted
            tuning.extend(dict(split=split, inner_fold=fold, target=name, actual_fitted_count=len(fit["features"]),
                               **row) for row in scores)

    panel = by_row.reset_index().sort_values("source_row").reset_index(drop=True)
    if not np.isfinite(panel[[f"{name}_pred" for name in tm.TARGETS]].to_numpy()).all():
        raise ValueError(f"Incomplete upstream predictions for split {split}")
    path = bundle_path(output, split)
    contents = dict(schema=tm.SCHEMA_VERSION, split=split, targets=outer_models, inner_models=inner_models,
                    panel=panel, count_tuning=pd.DataFrame(tuning), max_abs_outer_difference=tolerance)
    tm.atomic_write(path, lambda temporary: joblib.dump(contents, temporary, compress=1))
    tm.as_csv(panel_path(output, split), panel)
    return split, tolerance


def finish(output):
    panels, tuning, comparisons = [], [], []
    for split in SPLITS:
        data = joblib.load(bundle_path(output, split))
        panels.append(data["panel"])
        tuning.append(data["count_tuning"])
        comparisons.append(data["max_abs_outer_difference"])
    tm.as_csv(output / "panel_predictions.csv", pd.concat(panels, ignore_index=True))
    tm.as_csv(output / "crossfit_count_tuning.csv", pd.concat(tuning, ignore_index=True))
    nested.write_json(output / "validation.json", dict(
        splits=100, plots_per_split=56, development_plots_per_split=39, test_plots_per_split=17,
        plot_stage_predictions=16800, outer_predictions_matched=20400,
        max_abs_outer_prediction_difference=max(comparisons),
        development_crossfit="3 grouped folds in each 39-plot development split",
        crossfit_count_tuning="3 grouped subfolds entirely inside the 26 development plots of each model"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=tm.ROOT / "rebuilt" / OUT.relative_to(tm.ROOT))
    parser.add_argument("--fig45-results", type=Path, default=nested.OUT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--splits", type=int, nargs="+", default=SPLITS)
    args = parser.parse_args()
    splits = sorted(set(args.splits))
    if args.workers < 1 or not set(splits) <= set(SPLITS):
        parser.error("Use a positive worker count and split IDs from 1 to 100")
    output = args.output.resolve()
    (output / "models").mkdir(parents=True, exist_ok=True)
    (output / "panels").mkdir(parents=True, exist_ok=True)
    config = {"sources_sha256": fingerprints(args.fig45_results), "model": "VI+TI EAL+FS", "budget": tm.BUDGET,
              "counts": list(tm.FEATURE_COUNTS), "folds": 3, "reference": "fig45/heldout_predictions.csv.gz"}
    marker = output / "configuration.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != config:
            raise ValueError("Cached upstream bundles have different input/source fingerprints")
    else:
        nested.write_json(marker, config)
    missing = [split for split in splits if not bundle_path(output, split).is_file()]
    for split in splits:
        if bundle_path(output, split).is_file() and not panel_path(output, split).is_file():
            tm.as_csv(panel_path(output, split), joblib.load(bundle_path(output, split))["panel"])
    print(f"Upstream bundles: {len(missing)} requested, {len(splits) - len(missing)} cached", flush=True)
    if missing:
        inputs = load_inputs(output, args.fig45_results)
        if args.workers == 1:
            initialize(inputs)
            for split in missing:
                result, delta = run_split(split)
                print(f"Split {result:03d} saved, max held-out prediction error {delta:.3g}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=min(len(missing), args.workers),
                                     initializer=initialize, initargs=(inputs,)) as pool:
                jobs = [pool.submit(run_split, split) for split in missing]
                for n, job in enumerate(as_completed(jobs), 1):
                    split, delta = job.result()
                    print(f"Upstream {n}/{len(missing)} (split {split:03d}); max difference {delta:.3g}", flush=True)
    if all(bundle_path(output, split).is_file() for split in SPLITS):
        finish(output)


if __name__ == "__main__":
    main()
