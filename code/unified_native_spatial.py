"""Rebuild the 3D native texture, height-layer and LiDAR geometry features from the fitted models."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
import pandas as pd

from native_forests import TRAITS as BASE_TRAITS
from native_texture import METRICS, NativeGeometry, native_features
from point_support import _write_json_atomic, load_one_support
from point_predictors import build_point_predictors
from result_paths import CGI, ROOT, UPSTREAM_MODELS
from unified_native_forests import (SharedCPUForest, SharedOpenCLForest, model_paths,
                                    pack_models, sha256, standardized_points)
from build_unified_yield_cgi import write_csv


XYZ = ROOT / "data" / "原始点表与小区对应.csv"
OUTER = ROOT / "data" / "outer_splits.csv"
RAW_SUPPORT = ROOT / ".cache" / "native_points"
TRAITS = (*BASE_TRAITS, "CGI3")
TEXTURES = [f"3D__{trait}_{metric}" for trait in TRAITS for metric in METRICS]
HEIGHTS = [f"HGT__{trait}_H{level}" for trait in TRAITS for level in (10, 30, 50, 70, 90)]
GEOMETRY = ["GEO__relative_height_p95", "GEO__xy_occupancy"]
FEATURES = [*GEOMETRY, *HEIGHTS, *TEXTURES]
STATISTICS = ("mean", "max", "min", "std")
STAT_COLUMNS = [f"HGT__{trait}_{name}" for trait in TRAITS for name in STATISTICS]
INDEX = ["ID", "split"]
REFERENCE_STAGES = {"V6", "V12", "R2"}
_forest = None
_raw = None
_batch = None
_weights = None


def read_support_manifest(path, mapping):
    manifest = json.loads((path / "point_support_manifest.json").read_text(encoding="utf-8"))
    entries = {int(entry["annual_id"]): entry for entry in manifest["entries"]}
    if manifest["xy_spacing_m"] != 0 or set(entries) != set(mapping.ID):
        raise ValueError("Full native point support is required for every plot-stage")
    for row in mapping.itertuples(index=False):
        source = entries[row.ID]
        if (source["rows_point_support"] != source["rows_raw"] or source["plot_id"] != row.Plot_ID
                or source["stage"] != row.S or source["source_file"] != row.source_file
                or not (path / source["cache_file"]).is_file()):
            raise ValueError(f"Raw point support disagrees with the original archive for ID {row.ID}")
    return entries


def read_metadata(split, metadata, mapping, membership):
    folder = metadata / "by_split" / f"{split:03d}"
    stage = pd.read_csv(folder / "stage_features.csv", float_precision="round_trip")
    weights = pd.read_csv(folder / "CGI_weights.csv", float_precision="round_trip")
    # Coordinate/support identity is verified without assuming the CSV's row order.
    expected = mapping.set_index("ID")[["Plot_ID", "S"]].sort_index()
    expected["partition"] = expected.Plot_ID.map(membership.loc[membership.split.eq(split)].set_index("Plot_ID").partition)
    pd.testing.assert_frame_equal(stage.set_index("ID")[list(expected)].sort_index(), expected)
    if (not stage.split.eq(split).all() or set(stage.S) != REFERENCE_STAGES
            or not np.isfinite(stage[["yield", "yield_pred", "CGI3"]].to_numpy()).all()):
        raise ValueError(f"Unexpected stage-level metadata for split {split}")
    fields = ["predictor_mean", "predictor_sd", "weight"]
    transform = weights.set_index("trait").loc[list(BASE_TRAITS), fields].to_numpy().T
    if (not weights.split.eq(split).all() or not np.isfinite(transform).all() or (transform[1] <= 0).any()
            or not (np.isclose(abs(transform[2]).sum(), 1.) or not np.any(transform[2]))):
        raise ValueError(f"Invalid train-only CGI transform for split {split}")
    return stage, transform, {name: sha256(folder / name) for name in ("stage_features.csv", "CGI_weights.csv")}


def audit_inference(packed, model_files, raw, gpu):
    """Check variable input remapping against original fitted member predictions."""
    cpu = SharedCPUForest(packed)
    accelerator = None
    error = 0.
    try:
        if gpu:
            accelerator = SharedOpenCLForest(packed)
        for batch_index in sorted({1, len(model_files)}):
            split = cpu.design["splits"][batch_index - 1]
            bundle = joblib.load(model_files[split])
            folds = cpu.arrays["folds"][batch_index - 1]
            for fold in range(4):
                annual_id = int(np.flatnonzero(folds == fold)[0]) + 1
                support = load_one_support(raw / f"support_{annual_id:03d}.npz")
                sample = np.linspace(0, support.point_count - 1, min(2048, support.point_count), dtype=int)
                support = replace(support, xyz=support.xyz[sample], base=support.base[sample], source_row=support.source_row[sample])
                matrix = standardized_points(support, cpu.design["scaling"], order="C")
                actual = cpu.predict_points(matrix, batch_index, annual_id)
                targets = bundle["targets"] if not fold else bundle["inner_models"][fold]
                for j, trait in enumerate(BASE_TRAITS):
                    model = targets[trait]
                    inputs = build_point_predictors(support, model["features"])
                    scaler = model["scaler"]
                    x = scaler.transform(np.where(np.isfinite(inputs), inputs, scaler.mean_))
                    expected = sum(model["weights"][m] * member.predict(x) for m, member in model["members"].items())
                    np.testing.assert_allclose(actual[:, j], expected, atol=1e-10, rtol=1e-12)
                    error = max(error, float(np.abs(actual[:, j] - expected).max()))
                if accelerator is not None:
                    np.testing.assert_array_equal(accelerator.predict_points(matrix, batch_index, annual_id), actual)
    finally:
        if accelerator is not None:
            accelerator.close()
    return error


def initialize(packed, raw, batch, weights, backend):
    global _forest, _raw, _batch, _weights
    _forest = (SharedOpenCLForest if backend == "GPU" else SharedCPUForest)(packed)
    _raw, _batch, _weights = raw, batch, weights


def layer_groups(heights):
    relative = heights - np.min(heights)
    extent = relative.max()
    if not extent:
        return np.zeros(len(heights), dtype=int)
    return np.clip(np.floor(20 * relative / extent).astype(int), 0, 19)


def layer_means(values, bins, counts):
    result = {}
    for j, trait in enumerate(TRAITS):
        sums = np.bincount(bins, weights=values[:, j], minlength=20)
        mean = np.divide(sums, counts, out=np.full(20, np.nan), where=counts > 0)
        for level, index in zip((10, 30, 50, 70, 90), (1, 5, 9, 13, 17)):
            result[f"HGT__{trait}_H{level}"] = mean[index]
    return result


def run_plot(annual_id, backend):
    started = perf_counter()
    support = load_one_support(_raw / f"support_{annual_id:03d}.npz")
    scaled = standardized_points(support, _forest.design["scaling"], order="F" if backend == "GPU" else "C")
    geometry = NativeGeometry(support.xyz)
    height = support.xyz[:, 2]
    shape_features = dict(zip(GEOMETRY, (np.percentile(height - height.min(), 95), geometry.xy_occupancy)))
    bins = layer_groups(height)
    counts = np.bincount(bins, minlength=20)
    rows = []
    for index, split in enumerate(_forest.design["splits"], start=1):
        predicted = _forest.predict_points(scaled, index, annual_id)
        mean, sd, weight = _weights[split]
        values = np.column_stack([predicted, ((predicted - mean) / sd) @ weight])
        row = dict(ID=annual_id, split=split, **shape_features, **layer_means(values, bins, counts),
                   **native_features(geometry, values))
        for trait, trait_values in zip(TRAITS, values.T):
            data = (trait_values.mean(), trait_values.max(), trait_values.min(), trait_values.std(ddof=1))
            row.update((f"HGT__{trait}_{name}", number) for name, number in zip(STATISTICS, data))
        rows.append(row)
    write_csv(pd.DataFrame(rows, columns=[*INDEX, *FEATURES, *STAT_COLUMNS]), _batch / f"{annual_id:03d}.csv")
    return annual_id, perf_counter() - started


def texture_standardize(frame):
    rows = []
    for stage, group in frame.groupby("S", sort=False):
        training = group.loc[group.partition.eq("train"), TEXTURES]
        mean, sd = training.mean(), training.std(ddof=1)
        if len(training) != 39 or not np.isfinite(mean).all():
            raise ValueError(f"Expected finite texture training statistics for 39 plots at {stage}")
        applied = sd.mask(sd.le(1e-12) | ~np.isfinite(sd), 1.0)
        frame.loc[group.index, TEXTURES] = (group[TEXTURES] - mean) / applied
        rows.extend(dict(stage=stage, feature=c, n_train=len(training), mean=mean[c], sd=sd[c], applied_sd=applied[c])
                    for c in TEXTURES)
    return pd.DataFrame(rows)


def finalize_batch(batch, out, panels, signatures):
    split_ids = set(panels)
    records = []
    for annual_id in range(1, 169):
        table = pd.read_csv(batch / f"{annual_id:03d}.csv", float_precision="round_trip")
        if (table.columns.tolist() != [*INDEX, *FEATURES, *STAT_COLUMNS] or not table.ID.eq(annual_id).all()
                or set(table.split) != split_ids or table.split.duplicated().any()
                or not np.isfinite(table[[*GEOMETRY, *TEXTURES]].to_numpy()).all()
                or np.isinf(table[HEIGHTS].to_numpy()).any()):
            raise ValueError(f"Incomplete or invalid native output for plot-stage ID {annual_id}")
        records.append(table)
    combined = pd.concat(records, ignore_index=True)
    for split, raw in combined.groupby("split", sort=True):
        stage = panels[split].merge(raw[[*INDEX, *FEATURES]], on=INDEX, validate="one_to_one").sort_values("ID")
        if len(stage) != 168:
            raise ValueError(f"Incomplete prediction-to-spatial merge for split {split}")
        scales = texture_standardize(stage)
        folder = out / "by_split" / f"{split:03d}"
        geometry = stage.loc[stage.partition.eq("test"), ["split", "ID", "Plot_ID", "S"]]
        whole_points = geometry.merge(raw[[*INDEX, *STAT_COLUMNS]], on=INDEX, validate="one_to_one")
        write_csv(raw[[*INDEX, *FEATURES]].sort_values("ID"), folder / "stage_features_raw.csv")
        write_csv(whole_points, folder / "whole_point_statistics.csv")
        write_csv(stage, folder / "stage_features.csv")
        write_csv(scales, folder / "train_scalers.csv")
        _write_json_atomic(folder / "inputs.json", signatures[split])


def batch_name(signatures):
    digest = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    return f"{min(signatures):03d}_{max(signatures):03d}_{digest}"


def run_batch(model_dir, metadata, out, raw, splits, cpu_workers, gpu_workers):
    mapping = pd.read_csv(XYZ)
    membership = pd.read_csv(OUTER)
    entries = read_support_manifest(raw, mapping)
    models = model_paths(model_dir, splits)
    point_hash = sha256(raw / "point_support_manifest.json")
    files = {key: sha256(Path(__file__).with_name(key)) for key in
             ("unified_native_spatial.py", "unified_native_forests.py", "native_texture.py", "native_forests.py",
              "native_opencl.py", "point_predictors.py", "point_support.py")}
    panels, weights, signatures, complete = {}, {}, {}, set()
    for split in splits:
        panel, transform, inputs = read_metadata(split, metadata, mapping, membership)
        signature = dict(split=split, model_sha256=sha256(models[split]), point_manifest_sha256=point_hash,
                         metadata_sha256=inputs, code_sha256=files, xy_m=0.013, z_m=0.010, gray_levels=256)
        final = out / "by_split" / f"{split:03d}" / "inputs.json"
        if final.is_file():
            if signature != json.loads(final.read_text(encoding="utf-8")):
                raise ValueError(f"Native data were computed from different inputs in split {split}; use a fresh output path")
            if all((final.parent / key).is_file() for key in ("stage_features.csv", "train_scalers.csv", "stage_features_raw.csv", "whole_point_statistics.csv")):
                complete.add(split)
        panels[split], weights[split], signatures[split] = panel, transform, signature
    if complete == set(splits):
        print("All requested splits already have checked native spatial files.", flush=True)
        return
    prior = out / "checkpoints" / batch_name(signatures) / "inputs.json"
    if not prior.is_file():
        for split in complete:
            del panels[split], weights[split], signatures[split]
    models = {k: v for k, v in models.items() if k in panels}
    stem = batch_name(signatures)
    packed = out / "forest_cache" / stem
    batch = out / "checkpoints" / stem
    batch.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(batch / "inputs.json", {"splits": list(models)})
    design = pack_models(models, mapping, packed)
    print(f"Forest batch uses {len(design['scaling'])} standardized point predictors for {len(models)} splits", flush=True)
    todo = [i for i in entries if not (batch / f"{i:03d}.csv").is_file()]
    todo.sort(key=lambda i: entries[i]["rows_point_support"], reverse=True)
    if todo:
        error = audit_inference(packed, models, raw, gpu_workers > 0)
        print(f"Native inference audit vs fitted RFs, maximum absolute error {error:.3g}", flush=True)
        capacity = {key: size for key, size in (("CPU", cpu_workers), ("GPU", gpu_workers)) if size > 0}
        backends = dict.fromkeys(capacity, 0)
        remains = iter(todo)
        done = len(entries) - len(todo)
        start = perf_counter()
        with ExitStack() as stack:
            pools = {key: stack.enter_context(ProcessPoolExecutor(
                max_workers=size, initializer=initialize, initargs=(packed, raw, batch, weights, key)))
                     for key, size in capacity.items()}
            pending = {}

            def submit(key):
                annual_id = next(remains, None)
                if annual_id is not None:
                    pending[pools[key].submit(run_plot, annual_id, key)] = key

            for key, size in capacity.items():
                for _ in range(size):
                    submit(key)
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for result in finished:
                    key = pending.pop(result)
                    annual_id, seconds = result.result()
                    backends[key] += 1
                    done += 1
                    submit(key)
                    if done <= 3 or done % 12 == 0 or done == len(entries):
                        print(f"Native {stem}: {done}/168; point file {annual_id}, {key}, {seconds:.1f}s", flush=True)
        _write_json_atomic(batch / "audit.json", dict(plot_stage_files=len(entries), computed=dict(backends),
                          stage_split_rows=len(entries) * len(models), splits=list(models),
                          archive_points=sum(row["rows_raw"] for row in entries.values()),
                          elapsed_seconds=perf_counter() - start,
                          sklearn_max_abs_difference=error, exact_cpu_opencl_check=gpu_workers > 0))
    finalize_batch(batch, out, panels, signatures)
    print(f"Verified and exported {len(panels)} native spatial split tables", flush=True)


@contextmanager
def single_writer(directory):
    """Prevent two launches from writing the same final tables and checkpoints."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "native.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            from msvcrt import LK_NBLCK, locking

            locking(stream.fileno(), LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            flock(stream, LOCK_EX | LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=UPSTREAM_MODELS / "models")
    parser.add_argument("--metadata-dir", type=Path, default=CGI)
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "recomputed_spatial")
    parser.add_argument("--raw-support", type=Path, default=RAW_SUPPORT)
    parser.add_argument("--splits", type=int, nargs="+", default=list(range(1, 101)))
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--gpu-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    splits = sorted(set(args.splits))
    if not splits or not 1 <= min(splits) <= max(splits) <= 100 or min(args.cpu_workers, args.gpu_workers) < 0:
        parser.error("Expected split IDs from 1 to 100 and nonnegative worker counts")
    if args.cpu_workers + args.gpu_workers < 1:
        parser.error("At least one CPU or GPU worker is required")
    if not 1 <= args.batch_size <= 10:
        parser.error("Expected a batch size from 1 to 10 to limit memory usage")
    with single_writer(args.out):
        for start in range(0, len(splits), args.batch_size):
            run_batch(args.model_dir, args.metadata_dir, args.out, args.raw_support,
                      splits[start:start + args.batch_size], args.cpu_workers, args.gpu_workers)


if __name__ == "__main__":
    main()
