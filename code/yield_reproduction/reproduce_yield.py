"""Rebuild the seven-model Table 8 and Figure 7 from archived data or refitted models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

from plot_figure7 import MODELS, N_POOLED, N_SPLITS, N_TEST, N_TRAIN, REFERENCES, SCOPE, draw, read_tables
from yield_models import S2_MODEL, SPLITS, STAGES, confidence


KEY = ["split", "preset", "model", "Plot_ID"]
VALUES = ["observed", "predicted"]
LABELS = {model: label for model, (label, _) in MODELS.items()}
ADDED = dict(zip(MODELS, (0, 0, 1, 2, 20, 20, 20), strict=True))
SCORES = ["R2", "RMSE"]
MEANS = ["mean_R2", "mean_RMSE", "pooled56_R2", "pooled56_RMSE"]


def load_table(path, **kwargs):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip", **kwargs)


def check_forecasts(forecasts, splits):
    observed = forecasts.groupby("Plot_ID")["observed"]
    rows = forecasts.merge(splits, on=["split", "Plot_ID"], how="left", validate="many_to_one")
    counts = rows.groupby(["split", "preset", "model"]).size()
    expected = pd.MultiIndex.from_product((SPLITS, STAGES, MODELS), names=counts.index.names)
    if (forecasts.duplicated(KEY).any()
            or not rows.partition.eq("test").all()
            or not counts.reindex(expected).eq(N_TEST).all()
            or len(counts) != len(expected)
            or forecasts.Plot_ID.nunique() != N_POOLED
            or not observed.nunique().eq(1).all()
            or not np.isfinite(forecasts[VALUES].to_numpy(float)).all()):
        raise ValueError("Expected 100 × 3 × 7 × 17 aligned held-out forecasts")


def performance(group):
    y = group.observed.to_numpy()
    errors = group.predicted.to_numpy() - y
    sse = np.square(errors).sum()
    sst = np.square(y - y.mean()).sum()
    rmse = np.sqrt(sse / len(y))
    return pd.Series({"R2": 1 - sse / sst, "RMSE": rmse, "n_predictions": len(y),
                      "nRMSE_percent": 100 * rmse / abs(y.mean())})


def summarize(forecasts):
    season = forecasts.groupby(["split", "model", "Plot_ID"], as_index=False).agg(
        observed=("observed", "first"), predicted=("predicted", "mean"),
    )
    by_split = season.groupby(["split", "model"]).apply(performance, include_groups=False).reset_index()
    by_split["preset"] = SCOPE
    pooled = season.groupby(["model", "Plot_ID"], as_index=False).agg(
        observed=("observed", "first"), predicted=("predicted", "mean"), heldout_splits=("split", "nunique"),
    )
    pooled["preset"] = SCOPE
    pooled_scores = pooled.groupby("model").apply(performance, include_groups=False).add_prefix("pooled56_")
    pooled_scores = pooled_scores.rename(columns={"pooled56_n_predictions": "pooled_plot_count"})
    summary = by_split.groupby("model").agg(
        n_splits=("split", "nunique"), mean_R2=("R2", "mean"), sd_R2=("R2", "std"),
        mean_RMSE=("RMSE", "mean"), sd_RMSE=("RMSE", "std"),
        mean_nRMSE_percent=("nRMSE_percent", "mean"),
    ).join(pooled_scores).loc[list(MODELS)].reset_index()
    summary = summary.assign(preset=SCOPE, label=summary.model.map(LABELS), added_features=summary.model.map(ADDED))
    summary["total_inputs"] = 1 + summary.added_features
    wide = by_split.pivot(index="split", columns="model", values=SCORES)
    paired, paired_splits = [], []
    for reference in REFERENCES:
        record = dict(preset=SCOPE, model=S2_MODEL, reference=reference, n_splits=N_SPLITS)
        delta = wide.xs(S2_MODEL, level="model", axis=1) - wide.xs(reference, level="model", axis=1)
        paired_splits.append(delta.add_prefix("delta_").reset_index().assign(
            preset=SCOPE, model=S2_MODEL, reference=reference))
        for metric in SCORES:
            differences = delta[metric]
            low, high = confidence(differences, n_train=N_TRAIN, n_test=N_TEST)
            better = differences.gt(0) if metric == "R2" else differences.lt(0)
            record.update({f"delta_{metric}": differences.mean(), f"{metric}_CI95_low": low,
                           f"{metric}_CI95_high": high, f"{metric}_better_splits": int(better.sum())})
        paired.append(record)

    stage = (forecasts.groupby(["preset", "split", "model"]).apply(performance, include_groups=False)
             .reset_index())
    stage_summary = stage.groupby(["preset", "model"], as_index=False).agg(
        n_splits=("split", "nunique"), mean_R2=("R2", "mean"), mean_RMSE=("RMSE", "mean"))
    stage_summary["label"] = stage_summary.model.map(LABELS)
    return {
        "main_summary": summary,
        "metrics_by_split": by_split,
        "pooled56_plot_predictions": pooled,
        "paired_deltas": pd.DataFrame(paired),
        "paired_deltas_by_split": pd.concat(paired_splits, ignore_index=True),
        "metrics_by_stage_and_split": stage,
        "summary_by_stage": stage_summary,
    }


def table8(summary):
    compact = summary[["label", *MEANS]].rename(
        columns={"label": "model", "mean_RMSE": "mean_RMSE_kg_ha", "pooled56_RMSE": "pooled56_RMSE_kg_ha"})
    for name in compact.columns[1:]:
        precision = 4 if name.endswith("R2") else 2
        compact[name] = compact[name].map(lambda x: f"{x:.{precision}f}")
    return compact


def verify_refit(predictions, candidates, reference, selected):
    pd.testing.assert_frame_equal(predictions.set_index(KEY).sort_index()[VALUES],
                                  reference.set_index(KEY).sort_index()[VALUES], atol=1e-9, rtol=0)
    keys = ["split", "position"]
    pd.testing.assert_frame_equal(candidates.set_index(keys).sort_index()[["trait", "formula_id", "ranking_score"]],
                                  selected.set_index(keys).sort_index()[["trait", "formula_id", "ranking_score"]],
                                  atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/04_fig7_yield_prediction/01_model_results")
    parser.add_argument("--figures", type=Path, help="Override the figure directory")
    parser.add_argument("--refit", action="store_true", help="Refit all seven models from the packaged feature table")
    parser.add_argument("--features", type=Path, help="Use a rebuilt plot-stage table for the refit")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.features and not args.refit:
        parser.error("--features requires --refit")

    data = ROOT / "data" / "yield"
    reference = load_table(data / "reference_stage_predictions.csv.gz")
    splits = load_table(data.parent / "outer_splits.csv")
    forecasts = reference
    if args.refit:
        from refit import refit
        forecasts, candidates = refit(data, workers=args.workers,
                                      features=args.features or data / "plot_stage_features.csv.gz")
        reference_selection = load_table(data / "reference_s2_selected.csv")
        verify_refit(forecasts, candidates, reference, reference_selection)
        print("Verified all 35700 held-out forecasts and 2000 S2 feature selections.", flush=True)

    check_forecasts(forecasts, splits)
    tables = summarize(forecasts)
    compact = table8(tables["main_summary"])
    expected = load_table(data / "manuscript_table8.csv", dtype=str)
    pd.testing.assert_frame_equal(compact, expected, check_exact=True)
    print("Verified all seven Table 8 rows against the manuscript.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in {**tables, "table8_manuscript": compact}.items():
        frame.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8")
    destination = (args.figures or (ROOT / "figures")) / "Fig7_2022_yield_prediction_short_labels"
    draw(*read_tables(args.output), destination)
    print(f"Saved tables to {args.output} and Figure 7 to {destination.with_suffix('.png')}.")


if __name__ == "__main__":
    main()

