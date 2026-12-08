"""Score full-season plot means for the 20 S2-selected 3DUI in each split."""

import json

import numpy as np
import pandas as pd

from build_fig6_selected_3dui import FOLDS, H20, SPLITS, STAGES, TEXTURE_FIELDS, TRAITS, WEIGHTS
from build_fig6_selected_3dui import label_for_display, pearson_by_column, read_inputs, texture_candidates
from result_paths import WHOLE_SEASON


OUT = WHOLE_SEASON


def full_season_split(split, membership, al_plots, selected, catalogue):
    columns = ["split", "Plot_ID", "S", "partition", "yield", *TEXTURE_FIELDS, *H20]
    stage = pd.read_csv(FOLDS / f"{split:03d}" / "stage_features.csv", usecols=columns,
                        float_precision="round_trip")
    if (len(stage) != 168 or not stage.split.eq(split).all()
            or not stage.partition.eq(stage.Plot_ID.map(membership)).all()
            or stage.duplicated(["Plot_ID", "S"]).any() or set(stage.S) != set(STAGES)
            or not stage.groupby("Plot_ID").S.nunique().eq(3).all()
            or not stage.groupby("Plot_ID")["yield"].nunique().eq(1).all()):
        raise ValueError(f"Split {split} must have three stage records and one harvest yield per plot")
    selected = selected.sort_values("position")
    if selected.position.tolist() != list(range(1, 21)):
        raise ValueError(f"Split {split} does not contain its 20 trained-model inputs")
    arrays = texture_candidates(stage, "3D", catalogue[WEIGHTS].to_numpy(float))
    structures = {name: index for index, name in enumerate(catalogue.structure)}
    inputs = arrays[:, [TRAITS.index(trait) for trait in selected.trait],
                    [structures[key] for key in selected.structure]]
    identifiers = [f"{trait}__{key}" for trait, key in zip(selected.trait, selected.structure)]
    labels = [label_for_display(name, formula) for name, formula in zip(selected.trait, selected.formula)]
    slots = pd.DataFrame(inputs, columns=identifiers, index=stage.index)
    indicator_data = pd.concat([stage[["Plot_ID", "partition", "yield", *H20]], slots], axis=1)
    grouped = indicator_data.groupby("Plot_ID", sort=True)
    predictors = grouped[[*identifiers, *H20]].mean()
    if not np.isfinite(predictors.to_numpy()).all():
        raise ValueError(f"Nonfinite full-season descriptor for split {split}")
    metadata = grouped[["partition", "yield"]].first()
    test = metadata.partition.eq("test").to_numpy()
    train = metadata.index.isin(al_plots)
    if test.sum() != 17 or train.sum() != len(al_plots) or np.any(test & train):
        raise ValueError(f"Split {split} must score 17 held-out plots disjoint from screening")
    x, y = predictors.to_numpy(float), metadata["yield"].to_numpy(float)
    r0, n0 = pearson_by_column(x[train], y[train])
    r1, n1 = pearson_by_column(x[test], y[test])
    height_traits = [name.split("__")[1].split("_")[0] for name in H20]
    height_labels = [key.replace("HGT__", "").replace("CGI3", "CGI").replace("_", " ") for key in H20]
    return pd.DataFrame(dict(
        split=split, family=["3DUI20"] * 20 + ["H20"] * 20, indicator=[*identifiers, *H20],
        feature_label=[*labels, *height_labels], trait=[*selected.trait, *height_traits],
        position=[*selected.position, *([pd.NA] * 20)], r_train=r0, r_test=r1,
        abs_r_train=np.abs(r0), abs_r_test=np.abs(r1), n_train=n0, n_test=n1))


def main():
    membership, query, selected, catalogue = read_inputs()
    correlations = pd.concat([full_season_split(
        split, membership.loc[membership.split.eq(split)].set_index("Plot_ID").partition,
        set(query.loc[query.split.eq(split)].Plot_ID), selected.loc[selected.split.eq(split)], catalogue)
        for split in SPLITS], ignore_index=True)
    if len(correlations) != 4000 or not correlations.n_test.eq(17).all():
        raise ValueError("Expected 40 correlations on 17 held-out plot means for each of 100 splits")
    per_split = correlations.groupby(["split", "family"], as_index=False).agg(
        mean_abs_r_train=("abs_r_train", "mean"), mean_abs_r_test=("abs_r_test", "mean"),
        n_defined_test=("r_test", "count"))
    summary = per_split.groupby("family", as_index=False).agg(mean_abs_r_train=("mean_abs_r_train", "mean"),
        mean_abs_r_test=("mean_abs_r_test", "mean"), sd_abs_r_test=("mean_abs_r_test", "std"),
        n_splits=("split", "nunique"), min_n_defined_test=("n_defined_test", "min"))
    paired = per_split.pivot(index="split", columns="family", values="mean_abs_r_test").reset_index()
    paired["delta_mean_abs_r_test"] = paired["3DUI20"] - paired["H20"]
    if not summary.n_splits.eq(100).all() or len(paired) != 100:
        raise ValueError("Incomplete full-season summary")

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"class_summary": summary, "class_summary_by_split": per_split,
             "correlations_by_split": correlations, "paired_differences": paired}
    for name, frame in files.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    checks = dict(selection_method="unique_pooled", n_splits=100, n_test_plots=17,
                  n_stages_averaged_within_plot=3, yield_observations_per_plot=1,
                  n_actual_3dui_per_split=20, existing_training_selected_bindings_reused=True,
                  n_feature_correlations=len(correlations), n_undefined_test=int(correlations.r_test.isna().sum()),
                  avg_paired_abs_r_difference=float(paired.delta_mean_abs_r_test.mean()),
                  higher_3dui_splits=int(paired.delta_mean_abs_r_test.gt(0).sum()))
    (OUT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(checks, flush=True)


if __name__ == "__main__":
    main()
