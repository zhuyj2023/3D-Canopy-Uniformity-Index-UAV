"""Recalculate Figure 6 associations with the new held-out trait-map models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from association_audit import association_summary, stage_associations
from fixed_association_report import BASIC_TEXTURE, FORMULAS, KEYS, METADATA, STAGES, TRAITS, load_split_manifest
from result_paths import FIXED_INDICATORS, ROOT, SPATIAL_FEATURES


SOURCE = SPATIAL_FEATURES / "by_split"
OUTPUT = FIXED_INDICATORS
IDENTIFIERS = ["split", "ID", *KEYS]
COMBINATIONS = [f"3D__{trait}_{name}" for trait in TRAITS for name in FORMULAS]
HEIGHT = [f"HGT__{trait}_H{layer}" for trait in TRAITS for layer in (10, 30, 50, 70, 90)]
WHOLE = [f"HGT__{trait}_{method}" for trait in TRAITS for method in ("mean", "max", "min", "std")]
FAMILIES = {"3D_texture_3DUI": [*BASIC_TEXTURE, *COMBINATIONS], "height_whole_point": [*HEIGHT, *WHOLE]}
FEATURES = [feature for family in FAMILIES.values() for feature in family]
PROVENANCE = "2022 unified EAL+FS trait maps; equal means of repeated outer-held-out plot-stage feature estimates"


def read_stage_features(source, manifest):
    frames = []
    columns = ["split", "partition", *KEYS, *METADATA, *BASIC_TEXTURE, *HEIGHT]
    for split, membership in manifest.groupby("split", sort=True):
        frame = pd.read_csv(source / f"{split:03d}" / "stage_features.csv", usecols=columns,
                            dtype={"Plot_ID": str, "N": str, "V": str}, float_precision="round_trip")
        actual = pd.MultiIndex.from_frame(frame[KEYS])
        expected = pd.MultiIndex.from_product([membership.Plot_ID, STAGES], names=KEYS)
        partitions = membership.set_index("Plot_ID").partition
        if (not frame.split.eq(split).all() or not actual.is_unique or set(actual) != set(expected)
                or not frame.partition.eq(frame.Plot_ID.map(partitions)).all()):
            raise ValueError(f"Plot, stage or partition mismatch in split {split}")
        heldout = frame.loc[frame.partition.eq("test")].drop(columns="partition").copy()
        if len(heldout) != 51:
            raise ValueError(f"Missing test records in split {split}")
        for trait in TRAITS:
            for formula, weight in FORMULAS.items():
                heldout[f"3D__{trait}_{formula}"] = sum(
                    coefficient * heldout[f"3D__{trait}_{metric}"] for metric, coefficient in weight.items())
        frames.append(heldout)
    return pd.concat(frames, ignore_index=True)


def merge_whole_point(heldout, whole_path):
    whole = pd.read_csv(whole_path, usecols=[*IDENTIFIERS, *WHOLE], float_precision="round_trip")
    if len(whole) != 5100:
        raise ValueError("Expected whole-point statistics on all 5100 held-out plot-stage records")
    records = heldout.merge(whole, on=IDENTIFIERS, how="inner", validate="one_to_one")
    if len(records) != len(heldout) or not np.isfinite(records[["yield", *FEATURES]].to_numpy()).all():
        raise ValueError("Missing or nonfinite feature values in the merged held-out dataset")
    for trait in TRAITS:
        minimum, average, maximum, std = [records[f"HGT__{trait}_{key}"] for key in ("min", "mean", "max", "std")]
        if (minimum.gt(average + 1e-10) | average.gt(maximum + 1e-10) | std.lt(0)).any():
            raise ValueError(f"Inconsistent whole-point summaries for {trait}")
    return records


def aggregate_heldout(heldout):
    grouped = heldout.groupby(KEYS, sort=False)
    if not grouped[METADATA].nunique(dropna=False).eq(1).all().all():
        raise ValueError("Plot-stage metadata or observed yield changes across outer splits")
    counts = grouped.size().rename("n_heldout_folds").reset_index()
    average = grouped[METADATA].first().join(grouped[FEATURES].mean()).reset_index().merge(
        counts, on=KEYS, validate="one_to_one")
    average = average.sort_values(["S", "ID"], key=lambda x: x.map({s: i for i, s in enumerate(STAGES)})
                                  if x.name == "S" else x).reset_index(drop=True)
    if len(average) != 168 or not average.groupby("S").Plot_ID.nunique().eq(56).all():
        raise ValueError("Expected exactly 56 distinct plots in each of the three growth stages")
    return average, counts


def feature_definitions():
    records = []
    descriptions = {"mean": "Whole-point arithmetic mean", "max": "Whole-point maximum",
                    "min": "Whole-point minimum", "std": "Whole-point sample standard deviation"}
    for family, features in FAMILIES.items():
        for feature in features:
            _, tail = feature.split("__", maxsplit=1)
            trait, metric = tail.split("_", maxsplit=1)
            if metric in FORMULAS:
                detail = " ".join(f"{w:+g} {name}" for name, w in FORMULAS[metric].items())
                type_name = "Fixed 3DUI combination"
            elif feature in BASIC_TEXTURE:
                detail, type_name = f"Train-standardized 3D GLCM {metric}", "3D GLCM base statistic"
            elif feature in HEIGHT:
                end = int(metric[1:])
                detail, type_name = f"Trait mean in the {end-5}–{end}% relative height layer", "Height-layer mean"
            else:
                detail, type_name = descriptions[metric], "Whole-point trait statistic"
            records.append(dict(feature=feature, feature_family=family, trait=trait, statistic=metric,
                                kind=type_name, definition=detail))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--whole", type=Path, default=OUTPUT / "heldout_whole_point_statistics.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = load_split_manifest(ROOT / "data" / "outer_splits.csv")
    heldout = merge_whole_point(read_stage_features(args.source, manifest), args.whole)
    averaged, counts = aggregate_heldout(heldout)
    results = stage_associations(averaged, FAMILIES, provenance=PROVENANCE)
    summaries = association_summary(results)
    if (len(results) != 408 or not results.holm_family_size.eq(68).all() or not results.n.eq(56).all()
            or len(summaries) != 12):
        raise ValueError("Expected 68 features, two methods, 56 plots, and three growth stages")
    args.output.mkdir(parents=True, exist_ok=True)
    definitions = feature_definitions()
    by_trait = results.merge(definitions[["feature", "trait"]], on="feature", validate="many_to_one").groupby(
        ["stage", "method", "feature_family", "trait"], as_index=False).agg(n_features=("feature", "size"),
                                                                         mean_abs_r=("abs_r", "mean"))
    tables = {"heldout_mean_plot_stage_features": averaged, "heldout_prediction_counts": counts,
              "stage_associations": results, "stage_association_summary": summaries,
              "stage_trait_association_summary": by_trait, "feature_definitions": definitions}
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", encoding="utf-8-sig", index=False)
    with args.whole.open("rb") as stream:
        whole_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    audit = dict(n_splits=100, heldout_stage_records=len(heldout), averaged_plot_stage_records=len(averaged),
                 plots_per_stage={s: 56 for s in STAGES}, minimum_heldout_folds=int(counts.n_heldout_folds.min()),
                 maximum_heldout_folds=int(counts.n_heldout_folds.max()),
                 feature_groups={group: len(features) for group, features in FAMILIES.items()},
                 holm_family_size=68, n_associations=len(results), undefined_r=int(results.r.isna().sum()),
                 whole_point_sha256=whole_sha256)
    (args.output / "validation.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(summaries.drop(columns="provenance").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
