"""Shared S2 screening and downstream forest estimators."""

from __future__ import annotations

from itertools import combinations


import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import RandomForestRegressor




STAGES = ("V6", "V12", "R2")
TRAITS = ("AGB", "PNC", "LCC", "CGI3")
TEXTURE = ("ASM", "CON", "ENT", "HOM")
LEVELS = (10, 30, 50, 70, 90)
WEIGHTS = [f"w_{metric}" for metric in TEXTURE]
H20 = [f"HGT__{trait}_H{p}" for trait in TRAITS for p in LEVELS]
GEOMETRY = ["GEO__relative_height_p95", "GEO__xy_occupancy"]
BASE = ["yield_pred"]
META = ["split", "Plot_ID", "S", "partition", "yield"]
RF = dict(n_estimators=96, min_samples_leaf=2, max_features=1.0, random_state=20261203, n_jobs=1)
SPLITS = tuple(range(1, 101))
BUDGET = 50
S2_MODEL = "3D_unique_pooled"


def candidate_catalogue():
    """Enumerate the 36 original two-term weight combinations."""
    orientation = (1, -1, -1, 1)
    rows = []
    for left, right in combinations(range(4), 2):
        for size in (1, 2, 3):
            for sign in (-1, 1):
                weights = np.zeros(4)
                weights[left] = orientation[left] * size / 4
                weights[right] = orientation[right] * sign * (4 - size) / 4
                formula = " ".join(f"{weight:+.2f}*{metric}" for metric, weight in zip(TEXTURE, weights) if weight)
                rows.append(dict(structure=f"W{5 + len(rows):03d}", formula=formula,
                                 **dict(zip(WEIGHTS, weights))))
    result = pd.DataFrame(rows)
    assert len(result) == 36 and not result.duplicated(WEIGHTS).any()
    return result


def slot(layout, family, position):
    return f"texture__{layout}_{family}_{position:02d}"


S2_FEATURES = [slot("3D", "direct", i) for i in range(1, 21)]


def specifications():
    return {
        "raw_yield_pre": BASE,
        "RF_yield_pre": BASE,
        "B_CGI3": [*BASE, "CGI3"],
        "B_geometry": [*BASE, *GEOMETRY],
        "B_H20": [*BASE, *H20],
        S2_MODEL: [*BASE, *S2_FEATURES],
    }


def selected_al_rows(query_path, memberships):
    queries = pd.read_csv(query_path)
    queries = queries.loc[queries["mode"].eq("full") & queries.target.eq("yield") & queries.arm.eq("EAL")].copy()
    if set(queries.split) != set(SPLITS) or not set(queries.S).issubset(STAGES):
        raise ValueError("The full-mode yield EAL query archive must cover all 100 splits and valid stages")
    budget = queries.groupby(["split", "member"]).size()
    if not budget.eq(BUDGET).all() or not budget.groupby("split").size().eq(5).all():
        raise ValueError(f"Expected five yield EAL members with {BUDGET} queried stage records each")
    if queries.duplicated(["split", "member", "Plot_ID", "S"]).any():
        raise ValueError("A member selected the same plot-stage record more than once")
    tagged = queries.merge(memberships, on=["split", "Plot_ID"], validate="many_to_one", how="left")
    if not tagged.partition.eq("train").all():
        raise ValueError("At least one queried yield record belongs to a held-out or unknown plot")
    unique_records = queries[["split", "Plot_ID", "S"]].drop_duplicates()
    ids = queries.groupby(["split", "Plot_ID"], as_index=False).agg(
        member_queries=("member", "size"), members=("member", lambda x: "|".join(sorted(set(x)))),
        queried_stages=("S", lambda x: "|".join(stage for stage in STAGES if stage in set(x))),
    )
    ids = ids.merge(unique_records.groupby(["split", "Plot_ID"]).size().rename("unique_query_records"),
                   on=["split", "Plot_ID"], validate="one_to_one")
    return queries.sort_values(["split", "member", "source_row"]), ids


def texture_candidates(frame, layout, coefficients):
    blocks = []
    for trait in TRAITS:
        base = frame[[f"{layout}__{trait}_{metric}" for metric in TEXTURE]].to_numpy(float)
        full = np.isfinite(base)
        matrix = np.where(full, base, 0) @ coefficients.T
        matrix[(~full).astype(np.uint8) @ (coefficients != 0).astype(np.uint8).T > 0] = np.nan
        blocks.append(matrix)
    return np.stack(blocks, axis=1)


def pearson_by_column(values, labels):
    values = values.reshape(len(labels), -1)
    finite = np.isfinite(values)
    n = finite.sum(axis=0)
    present = np.maximum(n, 1)
    x = np.where(finite, values, 0)
    y = np.where(finite, labels[:, None], 0)
    x = np.where(finite, x - x.sum(axis=0) / present, 0)
    y = np.where(finite, y - y.sum(axis=0) / present, 0)
    denominator = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    result = np.divide((x * y).sum(axis=0), denominator, out=np.full(values.shape[1], np.nan),
                       where=(denominator > 1e-12) & (n >= 3))
    return result, n


def rank_pooled(split, frame, query_plots, candidates, catalogue):
    """Rank candidates by absolute Pearson r on the pooled plot-stage development rows."""
    queried = frame.Plot_ID.isin(query_plots)
    ranking_rows = frame.loc[queried]
    counts = ranking_rows.groupby("S").Plot_ID.agg(["size", "nunique"]).reindex(STAGES)
    if not ranking_rows.partition.eq("train").all() or not counts.eq(len(query_plots)).all().all():
        raise ValueError(f"Split {split}: expected one row per stage for each queried development plot")

    rows = np.concatenate([np.flatnonzero(queried & frame.S.eq(stage)) for stage in STAGES])
    r, usable = pearson_by_column(candidates[rows], frame["yield"].to_numpy()[rows])
    names = [(trait, structure) for trait in TRAITS for structure in catalogue.structure]
    finite = sorted(np.flatnonzero(np.isfinite(r)), key=lambda i: (-abs(r[i]), names[i][1], names[i][0]))
    if len(finite) < len(S2_FEATURES):
        raise ValueError(f"Split {split}: fewer than 20 eligible 3DUI candidates")
    undefined = sorted(np.flatnonzero(~np.isfinite(r)), key=lambda i: (names[i][1], names[i][0]))
    order = [*finite, *undefined]
    rank = np.arange(1, len(order) + 1, dtype=np.int64)
    ranking = pd.DataFrame([names[i] for i in order], columns=["trait", "structure"])
    ranking = ranking.assign(split=split, family="direct", rank=rank, position=rank,
                             selected=rank <= len(S2_FEATURES), pearson_r=r[order],
                             ranking_score=np.abs(r[order]), n_plot_stage_rows=usable[order],
                             n_al_plots=len(query_plots))
    ranking = ranking.merge(catalogue, on="structure", validate="many_to_one")
    selected = [divmod(i, len(catalogue)) for i in finite[:len(S2_FEATURES)]]
    return selected, ranking


def inputs_for_period(frame, period, models):
    plot_yield = frame.groupby("Plot_ID", sort=True).agg(observed=("yield", "mean"), partition=("partition", "first"))
    fields = list(dict.fromkeys(column for names in models.values() for column in names))
    mean = frame.groupby("Plot_ID", sort=True)[fields].mean()
    if period == "mean_features":
        values = mean
    else:
        values = frame.loc[frame.S.eq(period)].set_index("Plot_ID")[fields].reindex(mean.index).copy()
        values[BASE] = mean[BASE]
    values = values.replace([np.inf, -np.inf], np.nan)
    medians = values.loc[plot_yield.partition.eq("train")].median().fillna(0)
    return plot_yield.join(values.fillna(medians))


def evaluate_period(split, frame, period, models):
    inputs = inputs_for_period(frame, period, models)
    training = inputs.loc[inputs.partition.eq("train")]
    testing = inputs.loc[inputs.partition.eq("test")]
    y = testing.observed.to_numpy()
    total = np.square(y - y.mean()).sum()
    predictions, metrics = [], []
    for name, columns in models.items():
        if name == "raw_yield_pre":
            pred = testing[columns[0]].to_numpy()
        else:
            pred = RandomForestRegressor(**RF).fit(training[columns].to_numpy(), training.observed).predict(
                testing[columns].to_numpy()
            )
        residual = pred - y
        error = np.square(residual).sum()
        rmse = np.sqrt(error / len(y))
        predictions.append(pd.DataFrame(dict(split=split, preset=period, model=name, Plot_ID=testing.index,
                                             observed=y, predicted=pred)))
        metrics.append(dict(split=split, preset=period, model=name, n_features=len(columns),
                            n_train=len(training), n_test=len(testing), R2=1 - error / total,
                            RMSE=rmse, nRMSE_percent=100 * rmse / abs(y.mean()), MAE=np.abs(residual).mean()))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics), inputs.reset_index().assign(split=split, preset=period)



def confidence(differences, n_train=39, n_test=17):
    radius = t.ppf(.975, len(differences) - 1) * differences.std(ddof=1) * np.sqrt(
        1 / len(differences) + n_test / n_train
    )
    return differences.mean() - radius, differences.mean() + radius

