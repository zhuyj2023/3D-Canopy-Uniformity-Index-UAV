"""Refit final S2 under restricted coefficients or alternative raw 3D texture settings."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd


REFERENCE = "final_s2"
EQUAL = "equal_weights"
OFFICIAL = (REFERENCE, "gray64", "voxel26mm", EQUAL)
META = ["split", "ID", "Plot_ID", "S", "partition", "yield", "yield_pred"]
METRICS = ["R2", "RMSE"]
ARCHIVED_KEYS = ["split", "preset", "model", "Plot_ID"]
SELECTION_KEYS = ["split", "position"]


def import_pipeline(repository):
    code = repository / "code"
    sys.path[:0] = [str(code / "yield_reproduction"), str(code)]


def fit_s2(job):
    from yield_models import (BASE, S2_FEATURES, S2_MODEL, STAGES, WEIGHTS, candidate_catalogue,
                              evaluate_period, rank_pooled, texture_candidates)

    split, frame, query_plots, equal = job
    frame = frame.sort_values("ID").reset_index(drop=True)
    catalogue = candidate_catalogue()
    if equal:
        catalogue = catalogue.loc[catalogue[WEIGHTS].abs().max(axis=1).eq(0.5)].reset_index(drop=True)
        if len(catalogue) != 12:
            raise ValueError("Expected 12 equal-magnitude formulae per trait")
    candidates = texture_candidates(frame, "3D", catalogue[WEIGHTS].to_numpy(float))
    selected, ranking = rank_pooled(split, frame, query_plots, candidates, catalogue)
    chosen = np.column_stack([candidates[:, trait, formula] for trait, formula in selected])
    data = pd.concat([frame, pd.DataFrame(chosen, columns=S2_FEATURES)], axis=1)
    model = {S2_MODEL: [*BASE, *S2_FEATURES]}
    predictions = [evaluate_period(split, data, stage, model)[0] for stage in STAGES]
    selections = ranking.loc[ranking.selected].rename(columns={"structure": "formula_id"})
    return pd.concat(predictions, ignore_index=True), selections


def fit_scenario(frame, query_sets, equal, pool):
    jobs = [(split, rows, query_sets.loc[split], equal) for split, rows in frame.groupby("split", sort=True)]
    results = list(map(fit_s2, jobs)) if pool is None else list(pool.map(fit_s2, jobs))
    predictions = pd.concat([result[0] for result in results], ignore_index=True)
    selections = pd.concat([result[1] for result in results], ignore_index=True)
    if (len(predictions) != len(jobs) * 3 * 17 or predictions.duplicated(ARCHIVED_KEYS).any()
            or len(selections) != len(jobs) * 20 or selections.duplicated(SELECTION_KEYS).any()):
        raise ValueError("S2 refit returned incomplete or duplicated predictions or selections")
    return predictions, selections


def verify_reference_predictions(predictions, data):
    from yield_models import S2_MODEL

    prediction_fields = ["observed", "predicted"]
    archived = pd.read_csv(data / "reference_stage_predictions.csv.gz", float_precision="round_trip")
    archived = archived.loc[archived.model.eq(S2_MODEL)]
    pd.testing.assert_frame_equal(predictions.set_index(ARCHIVED_KEYS)[prediction_fields].sort_index(),
                                  archived.set_index(ARCHIVED_KEYS)[prediction_fields].sort_index(),
                                  atol=1e-9, rtol=0)


def verify_reference(predictions, selections, data):
    verify_reference_predictions(predictions, data)
    selection_fields = ["trait", "formula_id", "ranking_score"]
    archived_selections = pd.read_csv(data / "reference_s2_selected.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(selections.set_index(SELECTION_KEYS)[selection_fields].sort_index(),
                                  archived_selections.set_index(SELECTION_KEYS)[selection_fields].sort_index(),
                                  atol=1e-12, rtol=0)


def prepare_variant(frame, path, splits, texture_columns):
    from unified_native_spatial import texture_standardize

    keys = ["split", "ID"]
    raw = pd.read_csv(path, usecols=[*keys, *texture_columns], float_precision="round_trip")
    if raw.duplicated(keys).any():
        raise ValueError(f"{path}: duplicated split and plot-stage ID")
    raw = raw.loc[raw.split.isin(splits)]
    if not np.isfinite(raw[texture_columns].to_numpy(float)).all():
        raise ValueError(f"{path}: nonfinite raw 3D metric")
    variant = frame.loc[frame.split.isin(splits), META].merge(raw, on=keys, how="outer", validate="one_to_one",
                                                              indicator=True)
    if not variant["_merge"].eq("both").all():
        raise ValueError(f"{path}: alternate texture rows do not cover the requested split and plot-stage IDs")
    variant = variant.drop(columns="_merge").sort_values(keys).reset_index(drop=True)
    scalers = []
    for split, group in variant.groupby("split", sort=True):
        scaled = group.copy()
        scalers.append(texture_standardize(scaled).assign(split=split))
        variant.loc[group.index, texture_columns] = scaled[texture_columns]
    return variant, pd.concat(scalers, ignore_index=True)


def sum_up(predictions):
    from reproduce_yield import performance
    from yield_models import STAGES, confidence

    observation_key = ["split", "preset", "model", "Plot_ID"]
    if (predictions.duplicated(["scenario", *observation_key]).any()
            or not set(predictions.preset).issubset(STAGES)
            or not np.isfinite(predictions[["observed", "predicted"]].to_numpy(float)).all()):
        raise ValueError("Expected unique finite stage predictions")
    reference = predictions.loc[predictions.scenario.eq(REFERENCE), [*observation_key, "observed"]]
    matched = predictions.merge(reference, on=observation_key, how="left", validate="many_to_one",
                                suffixes=("", "_reference"))
    if not matched.observed.eq(matched.observed_reference).all():
        raise ValueError("All scenarios must use the same held-out plots and measured yield as the reference")

    plots = predictions.groupby(["scenario", "split", "Plot_ID"], as_index=False).agg(
        observed=("observed", "first"), predicted=("predicted", "mean"), stages=("preset", "nunique"))
    if not plots.stages.eq(3).all() or not plots.groupby(["scenario", "split"]).size().eq(17).all():
        raise ValueError("Each evaluated split must contain 17 complete held-out plot records")
    by_split = plots.groupby(["scenario", "split"]).apply(performance, include_groups=False).reset_index()
    by_stage = predictions.groupby(["scenario", "split", "preset"]).apply(
        performance, include_groups=False).reset_index()
    baseline = by_split.loc[by_split.scenario.eq(REFERENCE)].set_index("split")
    rows, differences = [], []
    scenario_order = [name for name in OFFICIAL if name in set(by_split.scenario)]
    scenario_order.extend(sorted(set(by_split.scenario) - set(OFFICIAL)))
    scenarios = by_split.groupby("scenario", sort=False)
    for scenario in scenario_order:
        subset = scenarios.get_group(scenario)
        comparison = baseline.loc[subset.split]
        row = dict(scenario=scenario, n_splits=len(subset), n_test_plots=17)
        stage_plots = plots.loc[plots.scenario.eq(scenario)]
        pooled = stage_plots.groupby("Plot_ID", as_index=False).agg(observed=("observed", "first"),
                                                                     predicted=("predicted", "mean"))
        row["n_pooled_plots"] = len(pooled)
        pooled_scores = performance(pooled)
        pair = subset[["scenario", "split"]].copy()
        for metric in METRICS:
            delta = pd.Series(subset[metric].to_numpy() - comparison[metric].to_numpy())
            lower, upper = confidence(delta)
            row.update({f"mean_{metric}": subset[metric].mean(),
                        f"reference_{metric}": comparison[metric].mean(),
                        f"delta_{metric}": delta.mean(), f"{metric}_CI95_low": lower,
                        f"{metric}_CI95_high": upper, f"pooled_{metric}": pooled_scores[metric]})
            pair[f"{metric}_alternate"] = subset[metric].to_numpy()
            pair[f"{metric}_reference"] = comparison[metric].to_numpy()
            pair[f"delta_{metric}"] = delta.to_numpy()
        rows.append(row)
        differences.append(pair)
    return {"summary.csv": pd.DataFrame(rows), "scores_by_split.csv": by_split,
            "scores_by_stage_and_split.csv": by_stage,
            "paired_deltas_by_split.csv": pd.concat(differences, ignore_index=True),
            "heldout_plot_predictions.csv": plots.drop(columns="stages")}


def parse_texture_argument(value):
    scenario, separator, path = value.partition("=")
    if not separator or not path or not scenario.isidentifier() or scenario in {REFERENCE, EQUAL}:
        raise argparse.ArgumentTypeError(f"Expected an unused scenario name and path as NAME=PATH: {value}")
    return scenario, Path(path)


def input_digest(path):
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def write_outputs(output, tables):
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        table.to_csv(output / name, index=False, encoding="utf-8", compression=compression)
    print(tables["summary.csv"].to_string(index=False), flush=True)


def check_complete(predictions, selections=None):
    from yield_models import SPLITS, STAGES

    counts = predictions.groupby(["scenario", "split", "preset"]).size()
    expected = pd.MultiIndex.from_product((OFFICIAL, SPLITS, STAGES), names=counts.index.names)
    if set(counts.index) != set(expected) or not counts.reindex(expected).eq(17).all():
        raise ValueError("Expected four official settings, all 100 splits and 17 forecasts at each of three stages")
    if selections is not None:
        picked = selections.groupby(["scenario", "split"]).size()
        expected_picks = pd.MultiIndex.from_product((OFFICIAL, SPLITS), names=picked.index.names)
        if set(picked.index) != set(expected_picks) or not picked.reindex(expected_picks).eq(20).all():
            raise ValueError("Expected 20 selected features for each official setting and split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-only", type=Path, metavar="PATH",
                        help="Rebuild summaries from saved held-out stage predictions without refitting")
    parser.add_argument("--require-full", action="store_true",
                        help="Require all four official settings and all 100 splits")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--texture", action="append", default=[], type=parse_texture_argument,
                        metavar="NAME=PATH", help="CSV/GZ of unscaled 3D metrics, keyed by split and ID")
    parser.add_argument("--texture-splits", type=int, nargs="+", metavar="SPLIT",
                        help="Explicit matched subset for raw texture scenarios, default 1 through 100")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    repository = args.repository.resolve()
    import_pipeline(repository)
    data = repository / "data" / "yield"
    if args.predictions_only:
        if args.texture or args.texture_splits:
            parser.error("Texture arguments apply only when refitting")
        predictions = pd.read_csv(args.predictions_only, float_precision="round_trip")
        if args.require_full:
            check_complete(predictions)
        verify_reference_predictions(predictions.loc[predictions.scenario.eq(REFERENCE)], data)
        write_outputs(args.output, sum_up(predictions))
        return

    from refit import THREE_D, _read_inputs
    from yield_models import SPLITS

    if len({name for name, _ in args.texture}) != len(args.texture):
        parser.error("Each texture scenario name must be unique")
    texture_splits = sorted(set(args.texture_splits or SPLITS))
    if len(texture_splits) < 2 or not set(texture_splits).issubset(SPLITS):
        parser.error("--texture-splits must list at least two valid distinct split IDs")
    if args.require_full and (tuple(texture_splits) != SPLITS
                              or {name for name, _ in args.texture} != set(OFFICIAL) - {REFERENCE, EQUAL}):
        parser.error("--require-full needs both gray64 and voxel26mm and all 100 texture splits")
    feature_path = data / "plot_stage_features.csv.gz"
    features, queried = _read_inputs(data, feature_path)
    frame = features[[*META, *THREE_D]].copy()
    query_sets = queried.groupby("split").Plot_ID.agg(set)
    outcomes, scalers = {}, []
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        primaries = fit_scenario(frame, query_sets, equal=False, pool=pool)
        verify_reference(*primaries, data)
        outcomes[REFERENCE] = primaries
        print("Verified 5,100 archived S2 stage predictions and 2,000 feature selections.", flush=True)
        outcomes[EQUAL] = fit_scenario(frame, query_sets, equal=True, pool=pool)
        print("Fitted equal-magnitude coefficients on all 100 splits.", flush=True)
        for scenario, path in args.texture:
            variant, standardization = prepare_variant(frame, path, texture_splits, THREE_D)
            scalers.append(standardization.assign(scenario=scenario))
            outcomes[scenario] = fit_scenario(variant, query_sets, equal=False, pool=pool)
            print(f"Fitted {scenario} on {len(texture_splits)} splits.", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()

    predictions = pd.concat([result[0].assign(scenario=name) for name, result in outcomes.items()], ignore_index=True)
    selections = pd.concat([result[1].assign(scenario=name) for name, result in outcomes.items()], ignore_index=True)
    if args.require_full:
        check_complete(predictions, selections)
    tables = sum_up(predictions) | {
        "heldout_stage_predictions.csv.gz": predictions,
        "selected_s2_features.csv.gz": selections,
    }
    if scalers:
        tables["texture_training_scalers.csv.gz"] = pd.concat(scalers, ignore_index=True)
    write_outputs(args.output, tables)
    manifests = {path.relative_to(repository).as_posix(): input_digest(path) for path in (
        feature_path, data / "yield_al_queries.csv", data.parent / "outer_splits.csv",
        data / "reference_s2_selected.csv", data / "reference_stage_predictions.csv.gz")}
    provenance = {"inputs_sha256": manifests, "texture_splits": texture_splits,
                  "texture_sha256": {name: input_digest(path) for name, path in args.texture},
                  "n_stage_predictions": len(predictions), "n_selected_feature_rows": len(selections),
                  "prediction_rows_by_scenario": predictions.groupby("scenario").size().to_dict(),
                  "reference_verified_stage_predictions": len(primaries[0]),
                  "reference_verified_selections": len(primaries[1])}
    (args.output / "validation.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
