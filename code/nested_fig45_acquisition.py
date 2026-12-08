"""Frozen outer and plot-disjoint inner acquisitions for the nested Fig. 4–5 analysis."""

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import trait_models as tm
from result_paths import QUERY_RECORDS, REFERENCE_MODELS


BRANCH_FIELDS = {"VI": tm.VIs, "TI": tuple(tm.TEXTURE_INDEX), "VI+TI": tm.FEATURES}
SPLITS = tuple(range(1, 101))
INNER_FOLDS = (1, 2, 3)
JOINT_RESULTS = QUERY_RECORDS
BRANCH_RESULTS = REFERENCE_MODELS
JOINT_QUERIES = tm.DATA / "vi_ti_inner_queries.csv.gz"


def load_query_sets(source, target, manifest):
    """Return ordered outer query IDs and source-fitted acquisition designs.

    Outer queries use the original 2021-selected predictors and the original
    50 plot-stage records per member. Post-acquisition feature screening is
    a separate step performed by the caller using these frozen query IDs.
    """
    partitions = manifest.groupby(["split", "partition"]).size().unstack()
    if (manifest.duplicated(["split", "Plot_ID"]).any()
            or list(partitions.index) != list(SPLITS)
            or set(partitions.columns) != {"train", "test"}
            or not (partitions.train.eq(39) & partitions.test.eq(17)).all()):
        raise ValueError("Expected the 100 original 39/17 plot partitions.")

    joint = pd.read_csv(JOINT_RESULTS / "outer_active_and_random_queries.csv")
    joint = joint.loc[joint['mode'].eq("full") & joint.arm.eq("EAL")].assign(feature_set="VI+TI")
    branches = pd.read_csv(BRANCH_RESULTS / "new_branch_queries.csv.gz")
    queried = pd.concat([branches.loc[branches.arm.eq("EAL_FS")], joint], ignore_index=True)
    queried = queried.loc[queried.target.isin(tm.TARGETS)].copy()
    labels = queried.merge(manifest, on=["split", "Plot_ID"], how="left", validate="many_to_one")
    if not labels.partition.eq("train").all():
        raise ValueError("An outer acquisition row does not belong to its training partition.")
    row_keys = ["source_row", "Plot_ID", "S"]
    verified = queried.merge(target[row_keys], on=row_keys, how="inner", validate="many_to_one")
    if len(verified) != len(queried):
        raise ValueError("An outer acquisition row disagrees with the 2022 plot or stage.")

    keys = ["split", "feature_set", "target", "member"]
    known_groups = pd.MultiIndex.from_product([SPLITS, BRANCH_FIELDS, tm.TARGETS, tm.METHODS], names=keys)
    sizes = queried.groupby(keys, sort=False).source_row.agg(["size", "nunique"])
    if set(sizes.index) != set(known_groups) or not sizes.eq(tm.BUDGET).all().all():
        raise ValueError("Expected exactly 50 distinct ordered outer queries in every member.")
    rows = queried.groupby(keys, sort=False).source_row.agg(list).to_dict()
    outer = {
        (split, branch, name): {member: rows[split, branch, name, member] for member in tm.METHODS}
        for split in SPLITS for branch in BRANCH_FIELDS for name in tm.TARGETS
    }

    joint_ranks = pd.read_csv(JOINT_RESULTS / "source_year_selected_feature_ranks.csv")
    joint_ranks = joint_ranks.loc[joint_ranks['mode'].eq("full")].assign(feature_set="VI+TI")
    branch_ranks = pd.read_csv(BRANCH_RESULTS / "new_branch_feature_selection.csv")
    ranks = pd.concat([branch_ranks, joint_ranks], ignore_index=True)
    designs = {}
    for branch, fields in BRANCH_FIELDS.items():
        designs[branch] = {}
        for name in tm.TARGETS:
            selected = ranks.loc[ranks.feature_set.eq(branch) & ranks.target.eq(name) & ranks.selected]
            features = selected.sort_values("rank").feature.tolist()
            if not features or len(set(features)) != len(features) or not set(features) <= set(fields):
                raise ValueError(f"Invalid frozen 2021 acquisition features for {branch}, {name}.")
            designs[branch][name] = {
                "features": features,
                "scaler": StandardScaler().fit(source[features].to_numpy()),
            }
    return outer, designs


@lru_cache(maxsize=1)
def _read_joint_inner_queries():
    rows = pd.read_csv(JOINT_QUERIES)
    keys = ["split", "inner_fold", "target", "member"]
    expected = pd.MultiIndex.from_product([SPLITS, INNER_FOLDS, tm.TARGETS, tm.METHODS], names=keys)
    groups = rows.sort_values("query_order").groupby(keys, sort=False)
    order = list(range(1, tm.BUDGET + 1))
    if (set(groups.groups) != set(expected)
            or not groups.query_order.agg(list).map(lambda ranks: ranks == order).all()
            or not groups.source_row.nunique().eq(tm.BUDGET).all()):
        raise ValueError("Invalid saved VI+TI inner acquisition IDs.")
    return groups.source_row.agg(list).to_dict()


def load_joint_inner_queries(split):
    """Read ordered VI+TI inner queries from the saved fold-local acquisition IDs."""
    rows = _read_joint_inner_queries()
    return {inner: {target: {member: rows[split, inner, target, member] for member in tm.METHODS}
                    for target in tm.TARGETS}
            for inner in INNER_FOLDS}


def inner_query_sets(split, inner, branch, target, available, acquisition_designs, archived_bundle):
    """Return member query positions relative to the 26-plot inner training frame."""
    if (inner not in INNER_FOLDS or len(available) != 78 or available.Plot_ID.nunique() != 26
            or not available.groupby("Plot_ID").S.nunique().eq(3).all()
            or available.source_row.duplicated().any()):
        raise ValueError("Expected an intact 26-plot inner training frame with three stages per plot.")
    if branch != "VI+TI":
        design = acquisition_designs[branch][target]
        matrix = design["scaler"].transform(available[design["features"]].to_numpy())
        seed = tm.SEED + 10000 * split + 100 * tm.TARGET_SEED_INDEX[target] + 10 * inner
        return tm.active_selections(matrix, available[target].to_numpy(), seed)

    if archived_bundle is None:
        raise ValueError("VI+TI inner acquisition requires the original split archive.")
    positions = {int(row): index for index, row in enumerate(available.source_row)}
    archived = archived_bundle[inner][target]
    if set(archived) != set(tm.METHODS):
        raise ValueError(f"Unexpected archived inner ensemble members for split {split}, fold {inner}.")
    selections = {}
    for member in tm.METHODS:
        rows = archived[member]
        if len(rows) != tm.BUDGET or len(set(rows)) != tm.BUDGET or not set(rows) <= positions.keys():
            raise ValueError(f"Invalid or out-of-partition inner queries for split {split}, fold {inner}, {target}, {member}.")
        selections[member] = np.asarray([positions[row] for row in rows], dtype=int)
    return selections
