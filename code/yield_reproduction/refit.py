"""Refit all seven yield configurations from the processed plot–stage inputs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import yield_models as models


MATCHED_2D = "SHIFT2D_unique_pooled"
SPLITS = tuple(range(1, 101))
KEY = ["split", "Plot_ID", "partition"]
PLOT_STAGE_KEY = ["split", "ID", "Plot_ID", "S", "partition"]
THREE_D = [f"3D__{trait}_{metric}" for trait in models.TRAITS for metric in models.TEXTURE]
TWO_D = [f"SHIFT2D__{trait}_{metric}" for trait in models.TRAITS for metric in models.TEXTURE]
PREDICTION_COLUMNS = ["split", "preset", "model", "Plot_ID", "observed", "predicted"]
RANK_COLUMNS = ["split", "position", "trait", "formula_id", "ranking_score"]


def _read_inputs(data_dir: Path, features: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    memberships = pd.read_csv(data_dir.parent / "outer_splits.csv", usecols=KEY)
    if memberships.duplicated(["split", "Plot_ID"]).any() or memberships.Plot_ID.isna().any():
        raise ValueError("Expected one membership per physical plot in each split")
    sizes = memberships.groupby(["split", "partition"]).size().unstack()
    if (tuple(sizes.index) != SPLITS or set(sizes.columns) != {"train", "test"}
            or not sizes["train"].eq(39).all() or not sizes["test"].eq(17).all()
            or memberships.Plot_ID.nunique() != 56):
        raise ValueError("Expected 100 outer splits of the same 56 plots with 39 train and 17 test")

    fields = [*PLOT_STAGE_KEY, "yield", "yield_pred", "CGI3",
              *models.GEOMETRY, *models.H20, *THREE_D, *TWO_D]
    frame = pd.read_csv(features, usecols=fields, float_precision="round_trip")
    if (len(frame) != len(memberships) * len(models.STAGES)
            or frame.duplicated(["split", "ID"]).any()
            or frame.duplicated(["split", "Plot_ID", "S"]).any()
            or set(frame.S) != set(models.STAGES)):
        raise ValueError("Expected one feature row for each split, physical plot, and stage")
    coverage = frame.merge(memberships, how="left", on=KEY, validate="many_to_one", indicator=True)
    if not coverage["_merge"].eq("both").all():
        raise ValueError("Feature-table memberships differ from the frozen outer splits")
    sizes = frame.groupby(["split", "S", "partition"]).size().unstack()
    if not sizes["train"].eq(39).all() or not sizes["test"].eq(17).all():
        raise ValueError("Each split-stage group must contain 39 train and 17 test plots")
    if (not np.isfinite(frame[["yield", "yield_pred", *TWO_D]].to_numpy()).all()
            or not frame.groupby("Plot_ID")["yield"].nunique().eq(1).all()):
        raise ValueError("Expected finite yields and 2D features, with one harvest yield per physical plot")

    _, queried = models.selected_al_rows(data_dir / "yield_al_queries.csv", memberships)
    if not queried.groupby("split").size().between(37, 39).all():
        raise ValueError("Expected 37–39 distinct queried development plots per split")
    return frame, queried


def _fit_one(job: tuple[int, pd.DataFrame, set[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    split, frame, query_plots = job
    frame = frame.sort_values("ID").reset_index(drop=True)
    catalogue = models.candidate_catalogue()
    weights = catalogue[models.WEIGHTS].to_numpy(float)
    candidates = models.texture_candidates(frame, "3D", weights)
    selected, ranking = models.rank_pooled(split, frame, query_plots, candidates, catalogue)

    chosen_3d = np.column_stack([candidates[:, trait, formula] for trait, formula in selected])
    matched_names = [f"SHIFT2D__{models.TRAITS[trait]}_{metric}"
                     for trait, _ in selected for metric in models.TEXTURE]
    matched_weights = weights[[formula for _, formula in selected]]
    matched_metrics = frame[matched_names].to_numpy().reshape(len(frame), len(selected), len(models.TEXTURE))
    # Use the same trait and coefficient vector as each selected 3D slot.
    chosen_2d = np.einsum("pcf,cf->pc", matched_metrics, matched_weights)
    slots_2d = [f"texture__2D_matched_{i:02d}" for i in range(1, len(selected) + 1)]
    data = pd.concat([frame, pd.DataFrame(chosen_3d, columns=models.S2_FEATURES),
                      pd.DataFrame(chosen_2d, columns=slots_2d)], axis=1)
    specifications = models.specifications() | {MATCHED_2D: [*models.BASE, *slots_2d]}
    stage_forecasts = [models.evaluate_period(split, data, stage, specifications)[0]
                       for stage in models.STAGES]
    selected_rows = ranking.loc[ranking.selected].rename(columns={"structure": "formula_id"})
    return pd.concat(stage_forecasts, ignore_index=True)[PREDICTION_COLUMNS], selected_rows[RANK_COLUMNS]


def refit(data_dir: Path, workers: int, features: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the 35,700 stage forecasts and 2,000 selected S2 ranking rows."""
    if workers < 1:
        raise ValueError("At least one refit worker is required")
    frame, queried = _read_inputs(data_dir, features)
    plot_sets = queried.groupby("split").Plot_ID.agg(set)
    jobs = [(split, rows, plot_sets.loc[split]) for split, rows in frame.groupby("split", sort=True)]
    if workers == 1:
        outcomes = list(map(_fit_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            outcomes = list(pool.map(_fit_one, jobs))

    forecast = pd.concat([item[0] for item in outcomes], ignore_index=True)
    ranking = pd.concat([item[1] for item in outcomes], ignore_index=True)
    if (len(forecast) != 35_700 or forecast.duplicated(["split", "preset", "model", "Plot_ID"]).any()
            or len(ranking) != 2_000 or ranking.duplicated(["split", "position"]).any()):
        raise ValueError("Refit produced incomplete forecasts or S2 feature rankings")
    return forecast, ranking
