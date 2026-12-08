"""Pearson and partial Pearson associations at the plot level."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def _correlation(x: np.ndarray, y: np.ndarray, df: int) -> tuple[float, float]:
    """Compute r and its t-based two-sided p-value for the available df."""
    if df < 1:
        return np.nan, np.nan
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return np.nan, np.nan
    r = float(np.clip(np.dot(x, y) / denom, -1.0, 1.0))
    if abs(r) >= 1.0:
        return r, 0.0
    t = abs(r) * np.sqrt(df / (1.0 - r * r))
    return r, float(2 * stats.t.sf(t, df))


def _partial_correlation(
    x: np.ndarray, y: np.ndarray, controls: pd.DataFrame
) -> tuple[float, float, int]:
    factors = pd.get_dummies(controls.astype('category'), drop_first=True, dtype=float)
    design = np.column_stack((np.ones(len(x)), factors.to_numpy(dtype=float)))
    data = np.column_stack((x, y))
    coef, _, rank, _ = np.linalg.lstsq(design, data, rcond=None)
    residual = data - design @ coef
    df = len(x) - rank - 1
    tolerance = 100 * np.finfo(float).eps * np.linalg.norm(data, axis=0)
    if np.any(np.linalg.norm(residual, axis=0) <= tolerance):
        return np.nan, np.nan, int(df)
    r, p = _correlation(residual[:, 0], residual[:, 1], df)
    return r, p, int(df)


def _holm(raw_p: pd.Series) -> np.ndarray:
    """Reserve all prespecified tests in the family, including undefined r."""
    p = raw_p.to_numpy(dtype=float)
    ordered = np.argsort(np.where(np.isnan(p), 1.0, p), kind='stable')
    sorted_p = np.where(np.isnan(p[ordered]), 1.0, p[ordered])
    adjusted = np.empty_like(p)
    adjusted[ordered] = np.minimum(1.0, np.maximum.accumulate(sorted_p * np.arange(len(p), 0, -1)))
    adjusted[np.isnan(p)] = np.nan
    return adjusted


def stage_associations(
    table: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[str]],
    *,
    stage_col: str = 'S',
    cultivar_col: str = 'V',
    nitrogen_col: str = 'N',
    plot_col: str = 'Plot_ID',
    yield_col: str = 'yield',
    provenance: str,
) -> pd.DataFrame:
    """Use one test per feature, stage and method, with Holm across features.

    For partial Pearson r, residualize feature and yield separately on an
    intercept and categorical cultivar and nitrogen main effects. For N valid
    plots and design matrix rank q, the partial-correlation test uses N−q−1 df.
    Rows missing a measurement or factor are excluded for that feature. Plot
    identity must be unique within stage and harvested yield must agree across
    stages of the same plot. Combine repeated predicted features by plot-stage
    outside this function before invoking it.
    """
    id_cols = [stage_col, cultivar_col, nitrogen_col, plot_col]
    features = [col for group in feature_groups.values() for col in group]
    if not features or len(features) != len(set(features)):
        raise ValueError('Each feature must appear exactly once across nonempty feature groups.')
    if not table.columns.is_unique or set(features).intersection([*id_cols, yield_col]):
        raise ValueError('Feature columns must be distinct from identifiers and yield.')
    missing = set([*id_cols, yield_col, *features]) - set(table.columns)
    if missing:
        raise ValueError(f'Missing columns: {", ".join(sorted(missing))}')
    if table.empty or table[[stage_col, plot_col]].isna().any().any():
        raise ValueError('Input requires rows with nonmissing stage and plot identifiers.')
    if table.duplicated([stage_col, plot_col]).any():
        raise ValueError('Found repeated plot identifiers within a stage.')
    work = table.loc[:, [*id_cols, yield_col, *features]].copy()
    numeric = [yield_col, *features]
    work[numeric] = work[numeric].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    if (work.groupby(plot_col, sort=False)[yield_col].nunique(dropna=True) > 1).any():
        raise ValueError('At least one plot has inconsistent harvested yields across stages.')
    records = []
    for stage, block in work.groupby(stage_col, sort=False):
        for group, cols in feature_groups.items():
            for feature in cols:
                pair = block.loc[:, [feature, yield_col]].dropna()
                n = len(pair)
                pearson_df = n - 2
                r, p = _correlation(pair[feature].to_numpy(), pair[yield_col].to_numpy(), pearson_df)
                controls = block.loc[:, [feature, yield_col, cultivar_col, nitrogen_col]].dropna()
                partial_r, partial_p, partial_df = _partial_correlation(
                    controls[feature].to_numpy(),
                    controls[yield_col].to_numpy(),
                    controls.loc[:, [cultivar_col, nitrogen_col]],
                ) if len(controls) else (np.nan, np.nan, 0)
                row = dict(provenance=provenance, stage=stage, feature_family=group, feature=feature)
                records.extend([
                    dict(**row, method='Pearson', n=n, df=pearson_df, r=r, p_raw=p),
                    dict(**row, method='Partial Pearson', n=len(controls), df=partial_df, r=partial_r, p_raw=partial_p),
                ])
    results = pd.DataFrame(records)
    results['abs_r'] = results['r'].abs()
    results['holm_family_size'] = len(features)
    for _, block in results.groupby(['stage', 'method'], sort=False):
        results.loc[block.index, 'p_holm'] = _holm(block['p_raw'])
    stage_order = list(work[stage_col].drop_duplicates())
    results['_stage_order'] = results['stage'].map({s: i for i, s in enumerate(stage_order)})
    results['_method_order'] = results['method'].map({'Pearson': 0, 'Partial Pearson': 1})
    return results.sort_values(
        ['_stage_order', '_method_order', 'abs_r'], ascending=[True, True, False], kind='stable'
    ).drop(columns=['_stage_order', '_method_order'])


def association_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize the class mean and strongest association within each stage."""
    records = []
    for key, block in results.groupby(['provenance', 'stage', 'method', 'feature_family'], sort=False):
        tested = block.dropna(subset=['r']).sort_values('abs_r', ascending=False)
        strongest = tested.iloc[0] if len(tested) else None
        records.append(dict(
            zip(['provenance', 'stage', 'method', 'feature_family'], key),
            n_plots_min=int(block.n.min()),
            n_plots_max=int(block.n.max()),
            n_features=len(block),
            n_tested=len(tested),
            mean_abs_r=tested.abs_r.mean(),
            median_abs_r=tested.abs_r.median(),
            strongest_feature=strongest.feature if strongest is not None else '',
            strongest_r=strongest.r if strongest is not None else np.nan,
            strongest_p_holm=strongest.p_holm if strongest is not None else np.nan,
            n_holm_significant=int((tested.p_holm < 0.05).sum()),
        ))
    return pd.DataFrame(records)
