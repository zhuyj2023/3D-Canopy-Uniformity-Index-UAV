"""Fit and summarize training-adaptive RF+mRMR ensembles for Figures 4 and 5."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nested_fig45_acquisition as acquisition
import trait_models as tm
from result_paths import NESTED_FEATURE_SELECTION, REFERENCE_MODELS


OUT = NESTED_FEATURE_SELECTION
ORIGINAL = REFERENCE_MODELS
FEATURE_SETS = {"VI": tuple(tm.VIs), "TI": tuple(tm.TEXTURE_INDEX), "VI+TI": tuple(tm.FEATURES)}
STAGES = ("V6", "V12", "R2")
MAIN_SCOPES = ("pooled_stages", "plot_once")
SCORE_COLUMNS = {"R2": "R2", "RMSE": "RMSE", "nRMSE": "nRMSE_percent"}
SPLITS = range(1, 101)
_INPUTS = None


def write_json(path, payload):
    tm.atomic_write(path, lambda temporary: temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"))


def initialize(source, target, manifest, outer, query_designs, output):
    global _INPUTS
    _INPUTS = source, target, manifest, outer, query_designs, output


def cache_path(output, branch, split):
    return output / "checkpoints" / branch / f"{split:03d}.joblib"


def make_ranking(source, available, picked, fields, target, seed):
    rows = np.unique(np.concatenate(list(picked.values())))
    labeled = available.iloc[rows]
    X = np.r_[source[list(fields)].to_numpy(), labeled[list(fields)].to_numpy()]
    y = np.r_[source[target].to_numpy(), labeled[target].to_numpy()]
    indices = tm.rank_features(X, y, seed)
    return [fields[index] for index in indices], labeled


def predict_counts(source, train, evaluate, picked, ranking, target, seed, keep_weights=False):
    source_y = source[target].to_numpy()
    fit_by_count, estimates, weights = {}, [], []
    for requested in tm.FEATURE_COUNTS:
        count = min(requested, len(ranking))
        if count not in fit_by_count:
            features = ranking[:count]
            X = source[features].to_numpy()
            scaler = StandardScaler().fit(X)
            design = dict(features=features, X=scaler.transform(X), scaler=scaler, y=source_y)
            fit = tm.fit_ensemble(design, train, target, picked, seed)
            test_x = scaler.transform(evaluate[features].to_numpy())
            prediction = sum(fit["weights"][m] * fit["members"][m].predict(test_x) for m in tm.METHODS)
            fit_by_count[count] = prediction, fit["weights"], fit["training_RMSE"]
        prediction, member_weights, errors = fit_by_count[count]
        estimates.append(evaluate[["source_row", "Plot_ID", "S"]].assign(
            requested_count=requested, n_features=count, actual=evaluate[target].to_numpy(), predicted=prediction))
        if keep_weights:
            weights.extend(dict(requested_count=requested, n_features=count, member=method,
                                weight=member_weights[method], training_RMSE=errors[method])
                           for method in tm.METHODS)
    return pd.concat(estimates, ignore_index=True), weights


def aggregate_yield(frame):
    if (not frame.groupby("Plot_ID").S.nunique().eq(3).all()
            or not frame.groupby("Plot_ID").actual.nunique().eq(1).all()):
        raise ValueError("Yield scoring requires three predictions and one harvest value per plot")
    return frame.groupby("Plot_ID", sort=False)[["actual", "predicted"]].mean()


def tune_count(inner_predictions, target):
    rows = []
    for requested, estimates in inner_predictions.groupby("requested_count", sort=True):
        if len(estimates) != 117 or estimates.source_row.nunique() != 117:
            raise ValueError("Inner validation predictions must cover all 39 development plots exactly once")
        data = aggregate_yield(estimates) if target == "yield" else estimates
        rows.append(dict(requested_count=requested, min_inner_features=int(estimates.n_features.min()),
                         max_inner_features=int(estimates.n_features.max()), **tm.metrics(data.actual, data.predicted)))
    scores = pd.DataFrame(rows)
    best = int(scores.sort_values(["RMSE", "requested_count"]).requested_count.iloc[0])
    return best, scores.assign(selected=scores.requested_count.eq(best))


def audit_picked(picked, available, validation):
    if tuple(picked) != tm.METHODS or any(len(set(rows)) != tm.BUDGET or len(rows) != tm.BUDGET
                                          for rows in picked.values()):
        raise ValueError("Expected 50 distinct stage records per active-learning member")
    if any(len(rows) and (min(rows) < 0 or max(rows) >= len(available)) for rows in picked.values()):
        raise ValueError("Query row outside the allowed training rows")
    if not set(available.Plot_ID).isdisjoint(validation.Plot_ID):
        raise ValueError("A plot crosses a training/validation boundary")


def run_one(branch, split):
    source, target_year, manifest, outer, query_designs, output_dir = _INPUTS
    membership = target_year.Plot_ID.map(manifest[split])
    train = target_year.loc[membership.eq("train")].reset_index(drop=True)
    test = target_year.loc[membership.eq("test")].reset_index(drop=True)
    if (len(train) != 117 or len(test) != 51 or not test.groupby("S").Plot_ID.nunique().eq(17).all()):
        raise ValueError(f"Invalid outer plot allocation for split {split}")
    inner_splits = list(GroupKFold(n_splits=tm.INNER_FOLDS).split(train, groups=train.Plot_ID))
    train_pos = dict(zip(train.source_row, train.index))
    bundle = acquisition.load_joint_inner_queries(split) if branch == "VI+TI" else None
    fields = FEATURE_SETS[branch]
    frames = {key: [] for key in ("predictions", "weights", "inner_scores", "outer_ranks", "queries", "ranking_folds")}
    for target in tm.TARGETS:
        seed = tm.SEED + 10000 * split + 100 * tm.TARGET_SEED_INDEX[target]
        tag = dict(feature_set=branch, split=split, target=target)
        inner_estimates = []
        for inner, (inside, outside) in enumerate(inner_splits, start=1):
            available = train.iloc[inside].reset_index(drop=True)
            validation = train.iloc[outside].reset_index(drop=True)
            picked = acquisition.inner_query_sets(split, inner, branch, target, available, query_designs, bundle)
            audit_picked(picked, available, validation)
            inner_seed = seed + 10 * inner
            rank, labeled = make_ranking(source, available, picked, fields, target, inner_seed)
            estimate, _ = predict_counts(source, available, validation, picked, rank, target, inner_seed)
            inner_estimates.append(estimate)
            for member, rows in picked.items():
                frames["queries"].append(available.iloc[rows][["source_row", "Plot_ID", "S"]].assign(
                    **tag, inner_fold=inner, member=member))
            frames["ranking_folds"].append(dict(**tag, inner_fold=inner, available_plots=available.Plot_ID.nunique(),
                                               scored_plots=validation.Plot_ID.nunique(),
                                               acquired_rows=len(labeled), acquired_plots=labeled.Plot_ID.nunique(),
                                               ranked_features=len(rank)))
        best, tuning = tune_count(pd.concat(inner_estimates, ignore_index=True), target)
        frames["inner_scores"].append(tuning.assign(**tag))

        rows = outer[split, branch, target]
        picked = {method: np.array([train_pos[row] for row in rows[method]], dtype=int) for method in tm.METHODS}
        audit_picked(picked, train, test)
        rank, labeled = make_ranking(source, train, picked, fields, target, seed)
        estimates, weights = predict_counts(source, train, test, picked, rank, target, seed, keep_weights=True)
        frames["predictions"].append(estimates.assign(**tag, selected=estimates.requested_count.eq(best)))
        frames["weights"].extend(dict(**tag, **row, selected=row["requested_count"] == best) for row in weights)
        frames["outer_ranks"].extend(dict(**tag, rank=position, feature=feature, selected=position <= best)
                                     for position, feature in enumerate(rank, start=1))
        frames["ranking_folds"].append(dict(**tag, inner_fold=0, available_plots=39, scored_plots=17,
                                           acquired_rows=len(labeled), acquired_plots=labeled.Plot_ID.nunique(),
                                           ranked_features=len(rank)))
    output = {name: pd.concat(rows, ignore_index=True) if isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)
              for name, rows in frames.items()}
    path = cache_path(output_dir, branch, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    tm.atomic_write(path, lambda temporary: joblib.dump(output, temporary, compress=1))
    return branch, split


def test_scores(predictions):
    metrics = []
    identifiers = ["feature_set", "split", "target", "requested_count"]
    for (branch, split, target, count), frame in predictions.groupby(identifiers):
        scope = "plot_once" if target == "yield" else "pooled_stages"
        pooled = aggregate_yield(frame) if target == "yield" else frame
        for name, data in [(scope, pooled), *frame.groupby("S")]:
            expected = 51 if name == "pooled_stages" else 17
            if len(data) != expected or (name != "pooled_stages" and name != "plot_once" and name not in STAGES):
                raise ValueError(f"Incomplete 2022 holdout: {branch}/{split}/{target}/{name}")
            metrics.append(dict(feature_set=branch, split=split, target=target, requested_count=count, scope=name,
                                n_features=int(frame.n_features.iat[0]), selected=bool(frame.selected.iat[0]),
                                **tm.metrics(data.actual, data.predicted)))
    return pd.DataFrame(metrics)


def summarize(metrics, groups, include_counts=False):
    stats = {f"{name}_{suffix}": (column, function) for name, column in SCORE_COLUMNS.items()
             for suffix, function in (("mean", "mean"), ("SD", "std"))}
    if include_counts:
        stats.update(n_features_min=("n_features", "min"), n_features_max=("n_features", "max"),
                     n_features_median=("n_features", "median"))
    result = metrics.groupby(groups, dropna=False, as_index=False).agg(
        n_splits=("split", "nunique"), n_per_split=("n", "first"), **stats)
    if not result.n_splits.eq(len(SPLITS)).all():
        raise ValueError("Each displayed group must cover all 100 splits")
    return result


def verify_and_summarize(frames, membership, outer_queries, output, reference_scores):
    predictions = frames["predictions"]
    identifiers = ["feature_set", "split", "target"]
    pred_keys = [*identifiers, "requested_count", "source_row"]
    expected_groups = len(FEATURE_SETS) * len(SPLITS) * len(tm.TARGETS)
    if len(predictions) != expected_groups * 51 * len(tm.FEATURE_COUNTS) or predictions.duplicated(pred_keys).any():
        raise ValueError("Missing or duplicated feature-count predictions")
    tag = predictions.merge(membership, on=["split", "Plot_ID"], validate="many_to_one", how="left")
    if not tag.partition.eq("test").all():
        raise ValueError("A final score contains a training record")
    test_by_model = predictions.groupby([*identifiers, "source_row"])["actual"].agg(["size", "nunique"])
    if not (test_by_model["size"].eq(len(tm.FEATURE_COUNTS)) & test_by_model["nunique"].eq(1)).all():
        raise ValueError("Candidate models do not have identical holdout labels")
    queries = frames["queries"]
    n_inner_queries = expected_groups * tm.INNER_FOLDS * len(tm.METHODS) * tm.BUDGET
    if len(queries) != n_inner_queries:
        raise ValueError("Incomplete inner acquisition trace")
    nesting = queries.merge(membership, on=["split", "Plot_ID"], validate="many_to_one", how="left")
    if not nesting.partition.eq("train").all():
        raise ValueError("An inner query used an outer holdout")
    if not all(len(rows[method]) == tm.BUDGET for rows in outer_queries.values() for method in tm.METHODS):
        raise ValueError("Unexpected outer acquisition budget")
    scores = test_scores(predictions)
    current = scores.loc[scores.selected, [*identifiers, "scope", "n", *SCORE_COLUMNS.values()]].assign(method="EAL_FS")
    original = pd.read_csv(reference_scores, float_precision="round_trip")
    comparison = current.merge(original.loc[original.method.eq("EAL_FS")],
                               on=[*identifiers, "scope", "method"], validate="one_to_one")
    if len(comparison) != expected_groups * 4 or not comparison.n_x.eq(comparison.n_y).all():
        raise ValueError("Figure 4 baseline and adaptive models must share the same evaluation scopes")
    fig4_scores = pd.concat([original.loc[original.method.ne("EAL_FS")], current], ignore_index=True)
    fig4 = summarize(fig4_scores, ["feature_set", "target", "method", "scope"])
    if len(fig4) != 480:
        raise ValueError("Incomplete Figure 4 comparison grid")

    joint = scores.loc[scores.feature_set.eq("VI+TI")]
    fixed = summarize(joint, ["target", "requested_count", "scope"], include_counts=True).assign(selection="fixed_count")
    fixed["n_features"] = fixed["requested_count"]
    selected = summarize(joint.loc[joint.selected], ["target", "scope"], include_counts=True).assign(selection="train_cv")
    fig5 = pd.concat([fixed, selected], ignore_index=True)
    fig5["requested_count"] = fig5["requested_count"].astype("Int64")
    fig5["n_features"] = fig5["n_features"].astype("Int64")
    selected_counts = scores.loc[scores.selected & scores.scope.isin(MAIN_SCOPES),
                                  [*identifiers, "requested_count", "n_features"]].copy()
    frequencies = selected_counts.loc[selected_counts.feature_set.eq("VI+TI")].groupby(
        ["target", "requested_count"]).size().rename("splits").reset_index()
    fig5_stats = fig5.loc[fig5.selection.eq("train_cv")].sort_values(["target", "scope"])
    fig4_stats = fig4.loc[fig4.feature_set.eq("VI+TI") & fig4.method.eq("EAL_FS")].sort_values(["target", "scope"])
    np.testing.assert_allclose(fig4_stats.R2_mean, fig5_stats.R2_mean, rtol=1e-13)

    for name, frame in {"fig4_nested_summary": fig4.loc[fig4.scope.isin(MAIN_SCOPES)],
                        "fig4_nested_stage_summary": fig4.loc[fig4.scope.isin(STAGES)],
                        "fig4_nested_scores_by_split": fig4_scores, "fig5_nested_summary": fig5,
                        "fig5_selected_count_frequency": frequencies, "selected_counts_by_split": selected_counts,
                        "nested_candidate_scores_by_split": scores, "inner_count_cv_scores": frames["inner_scores"],
                        "outer_feature_ranks": frames["outer_ranks"], "ranking_fold_sizes": frames["ranking_folds"],
                        "member_weights": frames["weights"]}.items():
        tm.as_csv(output / f"{name}.csv", frame)
    for name, frame in {"heldout_predictions": predictions, "inner_active_queries": queries}.items():
        tm.atomic_write(output / f"{name}.csv.gz", lambda temporary: frame.to_csv(
            temporary, index=False, encoding="utf-8-sig", compression="gzip"))
    checks = dict(outer_splits=len(SPLITS), development_plots_per_split=39, test_plots_per_split=17,
                  inner_folds=tm.INNER_FOLDS, inner_queries_checked=n_inner_queries,
                  outer_queries_checked=expected_groups * len(tm.METHODS) * tm.BUDGET,
                  heldout_stage_predictions_checked=len(predictions), fig4_previous_model_scores_retained=len(fig4_scores)-len(current),
                  matched_fig4_and_fig5_adaptive_scores=len(fig5_stats))
    write_json(output / "validation.json", checks)
    print(fig5.loc[fig5.scope.isin(MAIN_SCOPES)].to_string(index=False), flush=True)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--splits", type=int, nargs="+", default=SPLITS)
    parser.add_argument("--output", type=Path,
                        default=tm.ROOT / "rebuilt" / OUT.relative_to(tm.ROOT))
    parser.add_argument("--reference-scores", type=Path, default=ORIGINAL / "fig4_scores_by_split.csv")
    args = parser.parse_args()
    splits = sorted(set(args.splits))
    if args.workers < 1 or not set(splits) <= set(SPLITS):
        parser.error("Use a positive worker count and split IDs from 1 to 100")
    output = args.output.resolve()

    source_path, target_path = (tm.DATA / f"{year}全年.csv" for year in (2021, 2022))
    split_path = tm.DATA / "outer_splits.csv"
    source, target = tm.read_features(source_path), tm.read_features(target_path)
    membership = pd.read_csv(split_path)
    partitions = {split: dict(zip(frame.Plot_ID, frame.partition)) for split, frame in membership.groupby("split")}
    assignments = membership.groupby(["split", "partition"]).Plot_ID.nunique().unstack()
    if (len(source) != 144 or len(target) != 168 or list(assignments.index) != list(SPLITS)
            or not (assignments.train.eq(39) & assignments.test.eq(17)).all()
            or membership.duplicated(["split", "Plot_ID"]).any()):
        raise ValueError("Expected the locked 100 plot splits with 39 development and 17 test plots each")
    outer, query_designs = acquisition.load_query_sets(source, target, membership)
    inputs = [source_path, target_path, split_path, Path(__file__), Path(acquisition.__file__), Path(tm.__file__),
              tm.ROOT / "code" / "ideal.py", acquisition.JOINT_QUERIES,
              ORIGINAL / "new_branch_queries.csv.gz", ORIGINAL / "new_branch_feature_selection.csv",
              acquisition.JOINT_RESULTS / "source_year_selected_feature_ranks.csv",
              acquisition.JOINT_RESULTS / "outer_active_and_random_queries.csv"]
    config = dict(hashes={path.relative_to(tm.ROOT).as_posix(): sha256(path) for path in inputs},
                  feature_counts=list(tm.FEATURE_COUNTS), trees=tm.RF_TREES, rank_trees=tm.RANK_TREES,
                  outer_query_mode="fixed archived training-only", inner_query_mode="reacquired within inner training plots",
                  rank_training="2021 observations plus union of current training acquisitions",
                  selection="minimum pooled inner out-of-fold RMSE with smaller-count tie break")
    output.mkdir(parents=True, exist_ok=True)
    settings = output / "configuration.json"
    if settings.exists() and json.loads(settings.read_text(encoding="utf-8")) != config:
        raise ValueError("Checkpoint settings changed; use a fresh result directory for a different analysis")
    if not settings.exists():
        write_json(settings, config)

    trials = [(branch, split) for split in SPLITS for branch in FEATURE_SETS]
    requested = [(branch, split) for split in splits for branch in FEATURE_SETS]
    missing = [(branch, split) for branch, split in requested if not cache_path(output, branch, split).is_file()]
    print(f"Starting {len(missing)} branch-splits, {len(requested) - len(missing)} already complete.", flush=True)
    workers_inputs = (source, target, partitions, outer, query_designs, output)
    if missing and args.workers == 1:
        initialize(*workers_inputs)
        for count, (branch, split) in enumerate(missing, start=1):
            run_one(branch, split)
            print(f"Completed {count}/{len(missing)} in this run ({branch}, split {split})", flush=True)
    elif missing:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(missing)), initializer=initialize,
                                 initargs=workers_inputs) as pool:
            jobs = [pool.submit(run_one, branch, split) for branch, split in missing]
            for count, job in enumerate(as_completed(jobs), start=1):
                branch, split = job.result()
                if count == 1 or count % 10 == 0 or count == len(missing):
                    print(f"Completed {count}/{len(missing)} in this run ({branch}, split {split})", flush=True)
    if not all(cache_path(output, branch, split).is_file() for branch, split in trials):
        return
    frames = {}
    for branch, split in trials:
        for key, frame in joblib.load(cache_path(output, branch, split)).items():
            frames.setdefault(key, []).append(frame)
    verify_and_summarize({key: pd.concat(rows, ignore_index=True) for key, rows in frames.items()},
                         membership, outer, output, args.reference_scores)


if __name__ == "__main__":
    main()
