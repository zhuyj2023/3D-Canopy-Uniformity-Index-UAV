"""Fit development-only three-trait CGI from the new cross-fitted upstream panels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from result_paths import CGI, NESTED_FEATURE_SELECTION, ROOT, UPSTREAM_MODELS

MAIN = ("AGB", "PNC", "LCC")
ALPHAS = np.geomspace(0.0001, 1.0, 41)



PANELS = UPSTREAM_MODELS / "panels"
OUTPUT = CGI
POINT_KEYS = ["Plot_ID", "S"]
TRAIT_COLUMNS = [f"{name}_pred" for name in [*MAIN, "yield"]]
EXPORT = ["split", "ID", "Plot_ID", "S", "N", "V", "partition", "inner_fold", "yield", *TRAIT_COLUMNS, "CGI3"]


def write_csv(table, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".part")
    table.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def fit_cgi(panel, names):
    """Select alpha with grouped, scaled validation on outer-training OOF predictions."""
    train = panel.loc[panel.partition == "train"]
    x = train[[f"{v}_pred" for v in names]].to_numpy(float)
    y = train[["yield_pred"]].to_numpy(float)
    groups = train.Plot_ID.to_numpy()
    err = np.zeros((3, ALPHAS.size))
    for i, (fit, validate) in enumerate(GroupKFold(3).split(x, y, groups)):
        xx, yy = StandardScaler().fit(x[fit]), StandardScaler().fit(y[fit])
        for j, alpha in enumerate(ALPHAS):
            model = Lasso(alpha=float(alpha), max_iter=10000)
            model.fit(xx.transform(x[fit]), yy.transform(y[fit]).ravel())
            pred = model.predict(xx.transform(x[validate]))
            y_pred = yy.inverse_transform(pred.reshape(-1, 1))
            err[i, j] = np.mean((y_pred - y[validate]) ** 2)
    alpha = float(ALPHAS[np.argmin(err.mean(axis=0))])
    xx, yy = StandardScaler().fit(x), StandardScaler().fit(y)
    model = Lasso(alpha=alpha, max_iter=10000).fit(xx.transform(x), yy.transform(y).ravel())
    norm = float(np.abs(model.coef_).sum())
    weights = model.coef_ / norm if norm else np.zeros(len(names))
    return {"names": names, "scaler": xx, "alpha": alpha,
            "weights": weights, "cv_rmse": float(err.mean(axis=0).min()**0.5)}


def cgi_from_columns(x, cgi):
    return cgi["scaler"].transform(x) @ cgi["weights"]


def locked_inputs():
    points = pd.read_csv(ROOT / "data" / "原始点表与小区对应.csv", usecols=["ID", *POINT_KEYS])
    manifest = pd.read_csv(ROOT / "data" / "outer_splits.csv")
    if sorted(points.ID) != list(range(1, 169)) or points.duplicated(POINT_KEYS).any():
        raise ValueError("Expected 168 unique plot-stage point files")
    keys = ["split", *POINT_KEYS]
    reference = pd.read_csv(NESTED_FEATURE_SELECTION / "heldout_predictions.csv.gz",
                            usecols=[*keys, "feature_set", "target", "selected", "predicted"],
                            float_precision="round_trip")
    joint = reference.loc[reference.feature_set.eq("VI+TI") & reference.selected]
    reference = joint.pivot(index=keys, columns="target", values="predicted").rename_axis(columns=None)
    reference = reference.rename(columns={target: f"{target}_pred" for target in (*MAIN, "yield")}).reset_index()
    if len(reference) != 5100:
        raise ValueError("The 100 Figure 4/5 joint test panels should contain exactly 5100 stage records")
    return points, manifest, reference


def fit_split(split, panel_path, points, manifest, reference, check_reference=True):
    panel = pd.read_csv(panel_path, float_precision="round_trip")
    if len(panel) != 168 or not panel.split.eq(split).all() or panel.duplicated(POINT_KEYS).any():
        raise ValueError(f"Invalid upstream plot-stage panel in split {split}")
    panel = points.merge(panel, on=POINT_KEYS, validate="one_to_one").sort_values("ID")
    if len(panel) != 168 or not np.isfinite(panel[["yield", *TRAIT_COLUMNS]].to_numpy()).all():
        raise ValueError(f"Incomplete or nonfinite CGI source data in split {split}")
    tagged = panel.merge(manifest.loc[manifest.split.eq(split)], on=["split", "Plot_ID"],
                         validate="many_to_one", suffixes=("", "_manifest"), how="left")
    if not tagged.partition.eq(tagged.partition_manifest).all():
        raise ValueError(f"Split {split} upstream membership differs from the locked split")
    if (not panel.partition.eq("test").eq(panel.inner_fold.eq(0)).all()
            or panel.groupby("Plot_ID").inner_fold.nunique().max() != 1
            or panel.groupby("inner_fold").Plot_ID.nunique().to_dict() != {0: 17, 1: 13, 2: 13, 3: 13}
            or not panel.groupby("Plot_ID")["yield"].nunique().eq(1).all()):
        raise ValueError(f"Split {split} does not contain the expected cross-fitted training and held-out plots")
    if check_reference:
        matched = panel.loc[panel.partition.eq("test")].merge(reference.loc[reference.split.eq(split)],
                   on=["split", *POINT_KEYS], suffixes=("", "_reference"), validate="one_to_one")
        if len(matched) != 51:
            raise ValueError(f"Split {split} could not match the Figure 4/5 test records")
        np.testing.assert_allclose(matched[TRAIT_COLUMNS].to_numpy(),
                                   matched[[f"{c}_reference" for c in TRAIT_COLUMNS]].to_numpy(),
                                   atol=1e-9, rtol=1e-12)
    cgi = fit_cgi(panel, MAIN)
    panel["CGI3"] = cgi_from_columns(panel[[f"{name}_pred" for name in MAIN]].to_numpy(), cgi)
    weights = pd.DataFrame([dict(split=split, CGI="CGI3", trait=trait, weight=cgi["weights"][i],
                       alpha=cgi["alpha"], cv_rmse=cgi["cv_rmse"], predictor_mean=cgi["scaler"].mean_[i],
                       predictor_sd=cgi["scaler"].scale_[i]) for i, trait in enumerate(MAIN)])
    return panel[EXPORT], weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, default=PANELS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--splits", type=int, nargs="+", default=list(range(1, 101)))
    args = parser.parse_args()
    available = sorted(set(args.splits))
    if not 1 <= min(available) <= max(available) <= 100:
        parser.error("Expected split IDs between 1 and 100")
    source = {i: args.panels / f"split_{i:03d}.csv" for i in available}
    missing = [str(path) for path in source.values() if not path.is_file()]
    if missing:
        parser.error(f"Missing upstream panel {missing[0]}")
    points, manifest, reference = locked_inputs()
    tables, fitted = [], 0
    for split in available:
        folder = args.output / "by_split" / f"{split:03d}"
        weights = folder / "CGI_weights.csv"
        panel = folder / "stage_features.csv"
        if weights.is_file() and panel.is_file():
            tables.append(pd.read_csv(weights, float_precision="round_trip"))
            continue
        values, params = fit_split(split, source[split], points, manifest, reference)
        write_csv(values, panel)
        write_csv(params, weights)
        tables.append(params)
        fitted += 1
    if tables:
        untouched = args.output / "CGI_weights.csv"
        if untouched.is_file():
            old = pd.read_csv(untouched, float_precision="round_trip")
            tables.append(old.loc[~old.split.isin(available)])
        combined = pd.concat(tables, ignore_index=True).sort_values(["split", "trait"])
        if combined.duplicated(["split", "trait"]).any() or not combined.groupby("split").size().eq(len(MAIN)).all():
            raise ValueError("Invalid CGI weight checkpoint tables")
        write_csv(combined, args.output / "CGI_weights.csv")
    print(f"CGI metadata verified for {len(available)} requested splits ({fitted} fitted this run)", flush=True)


if __name__ == "__main__":
    main()
