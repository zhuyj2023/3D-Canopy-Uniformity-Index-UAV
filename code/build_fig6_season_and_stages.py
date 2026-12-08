"""Assemble the unified full-season and stage-specific Figure 6 data."""

import numpy as np
import pandas as pd

from result_paths import FIG6_DATA, SELECTED_3DUI_BY_STAGE, WHOLE_SEASON


SEASON = WHOLE_SEASON
STAGES = SELECTED_3DUI_BY_STAGE
OUTPUT = FIG6_DATA
SCOPES = ("Whole season", "V6", "V12", "R2")
FAMILIES = ("3DUI20", "H20")


def read(folder, name):
    return pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")


def main():
    whole = read(SEASON, "class_summary").assign(scope="Whole season")
    stages = read(STAGES, "stage_summary").rename(columns={"stage": "scope"})
    comparison = pd.concat([whole, stages], ignore_index=True)
    keys = pd.MultiIndex.from_product([SCOPES, FAMILIES], names=["scope", "family"])
    comparison = comparison.set_index(keys.names).reindex(keys).reset_index()
    stage_fields = ["scope", "family", "mean_abs_r_test", "sd_abs_r_test", "n_splits"]
    comparison = comparison[stage_fields]
    if not comparison.n_splits.eq(100).all():
        raise ValueError("Each feature class must cover 100 splits for each time window")

    season_deltas = read(SEASON, "paired_differences").assign(scope="Whole season")
    phase_deltas = read(STAGES, "paired_stage_by_split").rename(columns={"stage": "scope"})
    paired = pd.concat([season_deltas, phase_deltas], ignore_index=True)
    if paired.duplicated(["scope", "split"]).any() or not paired.groupby("scope").size().eq(100).all():
        raise ValueError("Expected one paired difference per split and time window")
    for family in FAMILIES:
        observed = paired.groupby("scope")[family].mean().reindex(SCOPES)
        published = comparison.loc[comparison.family.eq(family), "mean_abs_r_test"]
        np.testing.assert_allclose(observed, published, rtol=0, atol=1e-12)
    np.testing.assert_allclose(paired.delta_mean_abs_r_test, paired["3DUI20"] - paired["H20"], atol=1e-12)
    wins = paired.groupby("scope").delta_mean_abs_r_test.agg(
        mean_difference="mean", n_splits="count", n_higher_3dui=lambda r: r.gt(0).sum()).reindex(SCOPES)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in {"stage_and_season_comparison": comparison, "paired_differences": paired,
                        "paired_summary": wins.reset_index()}.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(comparison.to_string(index=False))
    print(wins.to_string())


if __name__ == "__main__":
    main()
