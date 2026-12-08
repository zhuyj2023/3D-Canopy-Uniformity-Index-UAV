"""Trait predictors and active-learning utilities for plot-held-out maize analysis."""
from __future__ import annotations

import contextlib
import io
import itertools
import os
import warnings
from pathlib import Path

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGETS = ("AGB", "PNC", "LCC", "yield")
# Keep the validated per-target seeds after omitting inverse PNC from the analysis.
TARGET_SEED_INDEX = {"AGB": 0, "PNC": 1, "LCC": 2, "yield": 4}
METHODS = ("ideal", "greedy_x", "greedy_xy", "qbc", "irdm")
MODES = ("full", "stage_matched")
MATCHED_STAGES = ["V12", "R2"]
RAW_BANDS = ("blue", "green", "red", "redge", "nir")
BASES = tuple(f"{band}_{metric}" for band in ("B", "G", "R", "RE", "NIR")
              for metric in ("mean", "var", "hom", "con", "dis", "ent", "sm", "cor"))
TEXTURE_INDEX = {f"{a}{op}{b}": (a, b, op)
                 for a, b in itertools.combinations(BASES, 2) for op in ("-", "n", "/")}
VIs = ("CIgreen", "NDVI", "NIRv", "WDRVI", "PSSRa", "SAVI", "EVI2", "EVI", "RDVI",
       "PSND", "MSRre", "NDRE", "MTVI2", "CVI", "GLI", "LCI", "ND570", "TCARI", "OSAVI",
       "TCARI/OSAVI", "CSRI", "ARI_green_rededge", "VARI", "MTCI", "mNDblue")
FEATURES = (*VIs, *TEXTURE_INDEX.keys())
SEED = 42
BUDGET = 50
RF_TREES = 16
RANK_TREES = 48
FEATURE_COUNTS = (4, 8, 12, 16)
INNER_FOLDS = 3
SCHEMA_VERSION = 1

def vegetation_columns(frame, names):
    """Derive only requested values, using the stored band conventions."""
    b, g, r, e, n = (frame[f].to_numpy(dtype=float) for f in RAW_BANDS)
    functions = {
        "CIgreen": lambda: n / g - 1,
        "NDVI": lambda: (n - r) / (n + r),
        "NIRv": lambda: n * (n - r) / (n + r),
        "WDRVI": lambda: (0.1 * n - r) / (0.1 * n + r),
        "PSSRa": lambda: n / r,
        "SAVI": lambda: 1.5 * (n - r) / (n + r + 0.5),
        "EVI2": lambda: 2.5 * (n - r) / (n + 2.4 * r + 1),
        "EVI": lambda: 2.5 * (n - r) / (n + 6 * r - 7.5 * b + 1),
        "RDVI": lambda: (n - r) / np.sqrt(n + r),
        "PSND": lambda: (n - b) / (n + b),
        "MSRre": lambda: (n / e - 1) / np.sqrt(n / e + 1),
        "NDRE": lambda: (n - e) / (n + e),
        "MTVI2": lambda: 1.5 * (1.2 * (n - g) - 2.5 * (r - g))
        / np.sqrt((2 * n + 1) ** 2 - (6 * n - 5 * np.sqrt(r)) - 0.5),
        "CVI": lambda: n * r / g**2,
        "GLI": lambda: (2 * g - r - b) / (2 * g + r + b),
        "LCI": lambda: (n - e) / (n + r),
        "ND570": lambda: (e - g) / (e + g),
        "TCARI": lambda: 3 * ((e - r) - 0.2 * (e - g) * (e / r)),
        "OSAVI": lambda: 1.16 * (n - r) / (n + r + 0.16),
        "TCARI/OSAVI": lambda: 3 * ((e - r) - 0.2 * (e - g) * (e / r))
        / (1.16 * (n - r) / (n + r + 0.16)),
        "CSRI": lambda: e / g,
        "ARI_green_rededge": lambda: 1 / g - 1 / e,
        "VARI": lambda: (g - r) / (g + r - b),
        "MTCI": lambda: (n - e) / (e - r),
        "mNDblue": lambda: (b - e) / (b + n),
    }
    return {name: functions[name]() for name in names}


def prepare_point_features(frame, feature_names):
    """Build selected, consistently defined columns from raw fusion predictors."""
    required = list(dict.fromkeys(feature_names))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = vegetation_columns(frame, [name for name in required if name in VIs]) \
            if any(name in VIs for name in required) else {}
        for name in required:
            if name in values:
                continue
            left, right, operation = TEXTURE_INDEX[name]
            a = frame[left].to_numpy(dtype=float)
            b = frame[right].to_numpy(dtype=float)
            if operation == "-":
                values[name] = a - b
            elif operation == "n":
                values[name] = (a - b) / (a + b)
            else:
                values[name] = a / b
    return pd.DataFrame({key: values[key] for key in required}, index=frame.index)


def predict_target(bundle, frame, target):
    """Fit-free stacked prediction. Frame can contain raw or prepared columns."""
    target_bundle = bundle.get("targets", bundle)[target]
    features = target_bundle["features"]
    if set(features).issubset(frame.columns):
        prepared = frame
    else:
        prepared = prepare_point_features(frame, features)
    X = prepared[features].to_numpy(dtype=float)
    valid = np.isfinite(X).all(axis=1)
    output = np.full(len(X), np.nan, dtype=float)
    if valid.any():
        matrix = target_bundle["scaler"].transform(X[valid])
        output[valid] = sum(target_bundle["weights"][name] * member.predict(matrix)
                            for name, member in target_bundle["members"].items())
    return output


def read_features(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    n = frame["N"].astype(str).str.replace(r"^(?:N)?(\d+)$", r"N\1", regex=True)
    frame = frame.assign(Plot_ID=n + "__" + frame["V"], N=n,
                         source_row=np.arange(1, len(frame) + 1))
    frame["ARI_green_rededge"] = 1 / frame["green"] - 1 / frame["redge"]
    if frame.duplicated(["Plot_ID", "S"]).any():
        raise ValueError(f"Duplicate plot-stage records in {path}")
    if not np.isfinite(frame[[*FEATURES, *TARGETS]].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite plot-model values in {path}")
    return frame


def forest(seed, trees=RF_TREES):
    return RandomForestRegressor(n_estimators=trees, random_state=seed, n_jobs=1)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    mse = np.mean((actual - predicted) ** 2)
    rmse = float(np.sqrt(mse))
    variance = np.var(actual)
    return {"n": len(actual), "R2": float(1 - mse / variance) if variance > 0 else np.nan,
            "RMSE": rmse, "nRMSE_percent": float(100 * rmse / abs(actual.mean()))
            if actual.mean() else np.nan}


def bins(values):
    cutoffs = np.unique(np.quantile(values, [0.2, 0.4, 0.6, 0.8]))
    return np.searchsorted(cutoffs, values, side="right")


def rank_features(X, y, seed):
    impurity = forest(seed, RANK_TREES).fit(X, y).feature_importances_
    order = np.argsort(-impurity, kind="stable")
    candidates = [i for i in order if impurity[i] > 0.01][:32]
    if len(candidates) < min(FEATURE_COUNTS):
        candidates = list(order[:min(FEATURE_COUNTS)])
    target = bins(y)
    discrete = [bins(X[:, i]) for i in candidates]
    relevance = np.array([mutual_info_score(target, col) for col in discrete])
    redundancy = np.zeros((len(candidates), len(candidates)))
    for i, j in itertools.combinations(range(len(candidates)), 2):
        redundancy[i, j] = redundancy[j, i] = mutual_info_score(discrete[i], discrete[j])
    taken = []
    remaining = list(range(len(candidates)))
    while remaining:
        scores = relevance[remaining]
        if taken:
            scores = scores / (1e-6 + redundancy[np.ix_(remaining, taken)].mean(axis=1))
        best = remaining.pop(int(np.argmax(scores)))
        taken.append(best)
    return np.array([candidates[i] for i in taken])


def build_source_designs(source, feature_names=FEATURES, modes=MODES):
    designs, curve = {}, []
    for mode in modes:
        part = source if mode == "full" else source[source.S.isin(MATCHED_STAGES)]
        X = part[list(feature_names)].to_numpy()
        groups = part.Plot_ID.to_numpy()
        folds = list(GroupKFold(n_splits=3).split(X, groups=groups))
        designs[mode] = {}
        for target in TARGETS:
            y = part[target].to_numpy()
            predictions = {count: np.full(len(part), np.nan) for count in FEATURE_COUNTS}
            for index, (train, test) in enumerate(folds):
                ranking = rank_features(X[train], y[train], SEED + index)
                for count in FEATURE_COUNTS:
                    chosen = ranking[:count]
                    sub = forest(SEED).fit(X[np.ix_(train, chosen)], y[train])
                    predictions[count][test] = sub.predict(X[np.ix_(test, chosen)])
            values = {k: metrics(y, p) for k, p in predictions.items()}
            best = min(FEATURE_COUNTS, key=lambda count: (values[count]["RMSE"], count))
            order = rank_features(X, y, SEED)
            features = [feature_names[i] for i in order[:best]]
            scaler = StandardScaler().fit(X[:, order[:best]])
            scaled = scaler.transform(X[:, order[:best]])
            designs[mode][target] = {"features": features, "ranked_features": [feature_names[i] for i in order],
                                     "scaler": scaler, "X": scaled, "y": y,
                                     "source_model": forest(SEED).fit(scaled, y)}
            curve.extend({"mode": mode, "target": target, "requested_count": k,
                          "selected": k == best, **s} for k, s in values.items())
            print(f"source design {mode}/{target}: {best} requested, {len(features)} selected", flush=True)
    return designs, pd.DataFrame(curve)


def active_selections(X, y, seed):
    from ideal import ideal_training
    count = min(BUDGET, len(y) - 1)
    if count < BUDGET:
        raise ValueError(f"Not enough target records for the fixed budget: {len(y)}")
    result = {}
    for index, name in enumerate(METHODS):
        np.random.seed(seed + index)
        query_model = DecisionTreeRegressor(max_depth=5, min_samples_leaf=2, random_state=seed + index)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, selected, _ = ideal_training({"X": X.copy(), "Y": y.copy()}, query_model,
                                            pred_type="regression", n_init=count if name == "irdm" else 3,
                                            maxevals=count, train_interval=8, N_qbc=3,
                                            method=name, verbose=0)
        # The legacy routine internally sorts rows, and may round-trip features through
        # acquisition scaling. Recover original input IDs, allowing only floating error.
        mapped = []
        used = set()
        for features, response in zip(selected["X_act"], selected["Y_act"].ravel()):
            exact = np.flatnonzero((y == response) &
                                   np.isclose(X, features, rtol=1e-12, atol=1e-12).all(axis=1))
            row = next((j for j in exact if j not in used), -1)
            if row < 0:
                raise ValueError(f"Unmatched queried row in {name}")
            used.add(row)
            mapped.append(row)
        idx = np.asarray(mapped, dtype=int)
        if len(idx) != count or np.unique(idx).size != count or idx.min() < 0 or idx.max() >= len(X):
            raise ValueError(f"Invalid {name} query indices ({np.unique(idx).size}/{count})")
        if not np.allclose(selected["X_act"], X[idx], rtol=1e-12, atol=1e-12):
            raise ValueError(f"Query indices do not match acquisition values for {name}")
        result[name] = idx
    return result


def weights_from_training(errors):
    inverse = np.reciprocal(np.maximum(errors, 1e-12))
    return inverse / inverse.sum()


def fit_ensemble(design, pool, target, selections, seed):
    X = design["scaler"].transform(pool[design["features"]].to_numpy())
    y = pool[target].to_numpy()
    members, errors = {}, []
    for i, (method, picked) in enumerate(selections.items()):
        xx, yy = np.r_[design["X"], X[picked]], np.r_[design["y"], y[picked]]
        model = forest(seed + i).fit(xx, yy)
        members[method] = model
        errors.append(metrics(yy, model.predict(xx))["RMSE"])
    return {"features": design["features"], "scaler": design["scaler"], "members": members,
            "weights": dict(zip(members, weights_from_training(np.array(errors)))),
            "training_RMSE": dict(zip(members, errors))}


def atomic_write(path, callback):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    callback(temporary)
    os.replace(temporary, path)


def as_csv(path, data):
    atomic_write(path, lambda tmp: data.to_csv(tmp, index=False, encoding="utf-8-sig"))
