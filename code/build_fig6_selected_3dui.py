"""Trace the S2-selected 3DUI and score them on held-out plots at each stage."""

import json

import numpy as np
import pandas as pd

from result_paths import ROOT, SCREENING_TRACE, SELECTED_3DUI_BY_STAGE, SPATIAL_FEATURES
from yield_reproduction.yield_models import H20, SPLITS, STAGES, TEXTURE, TRAITS, WEIGHTS
from yield_reproduction.yield_models import candidate_catalogue, pearson_by_column, rank_pooled, texture_candidates


FOLDS = SPATIAL_FEATURES / "by_split"
OUTPUT = SELECTED_3DUI_BY_STAGE
TEXTURE_FIELDS = [f"3D__{trait}_{metric}" for trait in TRAITS for metric in TEXTURE]
FAMILIES = ("3DUI20", "H20")


def read_inputs():
    membership = pd.read_csv(ROOT / "data" / "outer_splits.csv")
    if (membership.duplicated(["split", "Plot_ID"]).any()
            or not membership.groupby(["split", "partition"]).size().unstack().eq({"test": 17, "train": 39}).all().all()):
        raise ValueError("Expected the original 39/17 split")
    queried = pd.read_csv(SCREENING_TRACE / "al_unique_ranking_plots.csv", usecols=["split", "Plot_ID"])
    tag = queried.merge(membership, on=["split", "Plot_ID"], how="left", validate="one_to_one")
    if not tag.partition.eq("train").all():
        raise ValueError("A screening plot is outside the 2022 training partition")
    selected = pd.read_csv(SCREENING_TRACE / "selected_20_3dui_inputs.csv", float_precision="round_trip")
    if (len(selected) != 2000 or set(selected.split) != set(SPLITS)
            or not selected["family"].eq("direct").all() or not selected.selected.all()
            or selected.duplicated(["split", "trait", "structure"]).any()
            or not selected.groupby("split").size().eq(20).all()):
        raise ValueError("Expected the actual S2-selected 20 entries per final model fit")
    catalogue = candidate_catalogue()
    stored = pd.read_csv(SCREENING_TRACE / "candidate_structures.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(catalogue, stored)
    joins = selected.merge(catalogue, on="structure", validate="many_to_one", suffixes=("", "_catalogue"))
    if len(joins) != 2000 or not joins.formula.eq(joins.formula_catalogue).all():
        raise ValueError("The final model inputs disagree with the fixed catalogue")
    for weight in WEIGHTS:
        np.testing.assert_array_equal(joins[weight], joins[f"{weight}_catalogue"])
    return membership, queried, selected, catalogue


def label_for_display(trait, formula):
    label = "CGI" if trait == "CGI3" else trait
    return f"{label} {formula.replace('*', ' ').replace('-', '−')}"


def evaluate_split(split, partition, selected, al_plots, catalogue):
    fields = ["split", "ID", "Plot_ID", "S", "partition", "yield", *TEXTURE_FIELDS, *H20]
    data = pd.read_csv(FOLDS / f"{split:03d}" / "stage_features.csv", usecols=fields,
                       float_precision="round_trip")
    data = data.sort_values("ID").reset_index(drop=True)
    if (len(data) != 168 or data.duplicated(["Plot_ID", "S"]).any() or not data.split.eq(split).all()
            or not data.partition.eq(data.Plot_ID.map(partition)).all()
            or not data.groupby("Plot_ID")["yield"].nunique().eq(1).all()):
        raise ValueError(f"Invalid plot-stage panel for split {split}")
    selected = selected.sort_values("position").reset_index(drop=True)
    if (selected.position.tolist() != list(range(1, 21)) or not selected.position.eq(selected["rank"]).all()
            or not selected.n_al_plots.eq(len(al_plots)).all()):
        raise ValueError(f"Ranking positions or query counts are invalid for split {split}")
    candidates = texture_candidates(data, "3D", catalogue[WEIGHTS].to_numpy(float))
    _, pooled_ranking = rank_pooled(split, data, al_plots, candidates, catalogue)
    expected = pooled_ranking.loc[pooled_ranking.selected].sort_values("position")
    if list(zip(expected.trait, expected.structure)) != list(zip(selected.trait, selected.structure)):
        raise ValueError(f"Recomputed S2 rankings differ from the fitted-model inputs for split {split}")
    np.testing.assert_allclose(expected.ranking_score, selected.ranking_score, atol=1e-12, rtol=1e-12)
    traits = [TRAITS.index(trait) for trait in selected.trait]
    structure_ids = {key: i for i, key in enumerate(catalogue.structure)}
    positions = [structure_ids[key] for key in selected.structure]
    combined = np.column_stack((candidates[:, traits, positions], data[H20].to_numpy(float)))
    notes = pd.concat([selected[["position", "trait", "structure", "formula"]].assign(family="3DUI20"),
                       pd.DataFrame(dict(family="H20", structure=H20))], ignore_index=True)
    labels = [label_for_display(trait, formula) for trait, formula in zip(selected.trait, selected.formula)]
    notes["feature_label"] = [*labels, *[name.replace("HGT__", "").replace("CGI3", "CGI").replace("_", " ")
                                        for name in H20]]
    actual = data["yield"].to_numpy(float)
    frames = []
    for stage in STAGES:
        same_stage = data.S.eq(stage).to_numpy()
        train = same_stage & data.Plot_ID.isin(al_plots).to_numpy()
        test = same_stage & data.partition.eq("test").to_numpy()
        if train.sum() != len(al_plots) or test.sum() != 17 or np.any(train & test):
            raise ValueError(f"Bad screening/test partition for split {split}, stage {stage}")
        train_r, train_n = pearson_by_column(combined[train], actual[train])
        test_r, test_n = pearson_by_column(combined[test], actual[test])
        np.testing.assert_allclose(train_r[:20], selected[f"r_{stage}"], atol=1e-12, rtol=1e-12)
        frames.append(notes.assign(split=split, stage=stage, r_train=train_r, r_test=test_r,
                                   n_train=train_n, n_test=test_n))
    return pd.concat(frames, ignore_index=True)


def main():
    membership, query, selected, catalogue = read_inputs()
    predictions = pd.concat([evaluate_split(
        split, membership.loc[membership.split.eq(split)].set_index("Plot_ID").partition,
        selected.loc[selected.split.eq(split)], set(query.loc[query.split.eq(split)].Plot_ID), catalogue)
        for split in SPLITS], ignore_index=True)
    if len(predictions) != 12000 or not predictions.n_test.eq(17).all():
        raise ValueError("Expected 12000 split-stage-indicator correlation records")
    predictions = predictions.assign(abs_r_train=predictions.r_train.abs(), abs_r_test=predictions.r_test.abs())
    split_means = predictions.groupby(["split", "stage", "family"], as_index=False).agg(
        mean_abs_r_train=("abs_r_train", "mean"), mean_abs_r_test=("abs_r_test", "mean"),
        n_valid_r_train=("r_train", "count"), n_valid_r_test=("r_test", "count"))
    stage = split_means.groupby(["stage", "family"], as_index=False).agg(
        mean_abs_r_train=("mean_abs_r_train", "mean"), mean_abs_r_test=("mean_abs_r_test", "mean"),
        sd_abs_r_test=("mean_abs_r_test", "std"), min_valid_r_test=("n_valid_r_test", "min"),
        n_splits=("split", "nunique"))
    paired = split_means.pivot(index=["split", "stage"], columns="family", values="mean_abs_r_test").reset_index()
    paired["delta_mean_abs_r_test"] = paired["3DUI20"] - paired["H20"]
    top = predictions.loc[predictions.family.eq("3DUI20")].copy()
    rank = top.groupby("position", as_index=False).agg(
        mean_abs_r_train=("abs_r_train", "mean"), mean_abs_r_test=("abs_r_test", "mean"), n_splits=("split", "nunique"))
    freq = top.groupby(["trait", "structure", "formula", "feature_label"], as_index=False).agg(
        selection_count=("split", "nunique"), mean_rank=("position", "mean"),
        mean_abs_r_train_when_selected=("abs_r_train", "mean"), mean_abs_r_test_when_selected=("abs_r_test", "mean"))
    freq = freq.sort_values(["selection_count", "mean_rank", "trait", "structure"],
                            ascending=[False, True, True, True]).reset_index(drop=True)
    if not stage.n_splits.eq(100).all() or len(paired) != 300 or freq.selection_count.sum() != 2000:
        raise ValueError("Incomplete 100-round summary")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {"indicator_correlations_by_split_and_stage": predictions, "class_means_by_split_and_stage": split_means,
              "stage_summary": stage, "rank_summary": rank, "paired_stage_by_split": paired,
              "selection_frequency": freq}
    for name, frame in tables.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    checks = dict(selection_method="unique_pooled", split_count=100, stage_count=3, candidates_per_split=144,
                  selected_model_features=2000,
                  distinct_selected_indicators=len(freq), actual_top20_verified_in_every_split=True,
                  test_plots_per_split_and_stage=17, training_al_plots_min=int(query.groupby("split").size().min()),
                  training_al_plots_max=int(query.groupby("split").size().max()),
                  test_undefined_correlations=int(predictions.r_test.isna().sum()),
                  both_groups_same_test_plots=True)
    (OUTPUT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(stage.to_string(index=False), flush=True)
    print(paired.groupby("stage").delta_mean_abs_r_test.agg(["mean", lambda x: (x > 0).sum()]).to_string(), flush=True)


if __name__ == "__main__":
    main()
