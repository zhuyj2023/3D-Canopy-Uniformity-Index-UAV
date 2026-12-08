"""Recompute the two C4 spatial variants from the final fold-specific trait models."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd

import native_texture
from build_unified_yield_cgi import write_csv
from native_texture import NativeGeometry, native_features
from point_support import _write_json_atomic, load_one_support
from rebuild_yield_stage_features import forest_batches, validate_stage_inputs, write_panel
from result_paths import ROOT
from unified_native_forests import SharedCPUForest, SharedOpenCLForest, sha256, standardized_points
from unified_native_spatial import OUTER, TEXTURES, XYZ, read_support_manifest, single_writer


SETTINGS = {
    "gray64": (0.013, 0.010, 64),
    "voxel26mm": (0.026, 0.020, 256),
}
KEY = ["split", "ID"]
BASELINE = "primary_audit"
_worker = None


def initialize_worker(cache, raw_support, splits, transforms, checkpoint, audit_split, backend):
    global _worker
    forest = (SharedOpenCLForest if backend == "gpu" else SharedCPUForest)(cache)
    indices = [(forest.design["splits"].index(split) + 1, split) for split in splits]
    _worker = forest, raw_support, indices, transforms, checkpoint, audit_split, backend


def extract_panel(annual_id):
    forest, raw_support, indices, transforms, checkpoint, audit_split, backend = _worker
    support = load_one_support(raw_support / f"support_{annual_id:03d}.npz")
    fine = NativeGeometry(support.xyz)
    coarse = NativeGeometry(support.xyz, spacing_xy=0.026, spacing_z=0.020)
    points = standardized_points(support, forest.design["scaling"], order="F" if backend == "gpu" else "C")
    rows = []
    for index, split in indices:
        predicted = forest.predict_points(points, index, annual_id)
        mean, sd, weight = transforms[split]
        traits = np.column_stack((predicted, ((predicted - mean) / sd) @ weight))
        rows.append({"split": split, "ID": annual_id, "setting": "gray64",
                     **native_features(fine, traits, gray_levels=64)})
        rows.append({"split": split, "ID": annual_id, "setting": "voxel26mm",
                     **native_features(coarse, traits)})
        if split == audit_split:
            rows.append({"split": split, "ID": annual_id, "setting": BASELINE,
                         **native_features(fine, traits)})
    write_csv(pd.DataFrame(rows, columns=[*KEY, "setting", *TEXTURES]), checkpoint / f"{annual_id:03d}.csv")
    return annual_id


def reference_raw(split, spatial, archived_checkpoint, entries):
    raw = spatial / "by_split" / f"{split:03d}" / "stage_features_raw.csv"
    if raw.is_file():
        return pd.read_csv(raw, usecols=[*KEY, *TEXTURES], float_precision="round_trip")
    if not archived_checkpoint.is_dir():
        raise ValueError(f"Primary raw texture audit requires {raw} or {archived_checkpoint}")
    records = []
    for annual_id in entries:
        path = archived_checkpoint / f"{annual_id:03d}.csv"
        panel = pd.read_csv(path, usecols=[*KEY, *TEXTURES], float_precision="round_trip")
        records.append(panel.loc[panel.split.eq(split)])
    return pd.concat(records, ignore_index=True)


def rebuild_batch(cache, splits, args, entries, transforms, provenance, point_hash):
    audit_split = splits[0]
    source = reference_raw(audit_split, args.spatial, args.reference_checkpoints / cache.name, entries)
    if (len(source) != len(entries) or set(source.ID) != set(entries)
            or not source.split.eq(audit_split).all() or not np.isfinite(source[TEXTURES].to_numpy()).all()):
        raise ValueError(f"Incomplete exact primary audit for split {audit_split}")
    signature = {
        "splits": splits, "backend": args.backend, "point_manifest_sha256": point_hash,
        "packed_metadata_sha256": sha256(cache / "metadata.json"), "settings": SETTINGS,
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, Path(native_texture.__file__).name, "unified_native_forests.py",
            "native_forests.py", "native_opencl.py", "point_predictors.py", "point_support.py")},
        "inputs": {str(split): provenance[split] for split in splits},
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    checkpoint = args.checkpoints / f"{min(splits):03d}_{max(splits):03d}_{digest}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(checkpoint / "inputs.json", signature)
    missing = [i for i in entries if not (checkpoint / f"{i:03d}.csv").is_file()]
    missing.sort(key=lambda i: entries[i]["rows_point_support"], reverse=True)
    started = perf_counter()
    if missing:
        worker_settings = (cache, args.raw_support, splits, {i: transforms[i] for i in splits},
                           checkpoint, audit_split, args.backend)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(missing)), initializer=initialize_worker,
                                 initargs=worker_settings) as pool:
            futures = [pool.submit(extract_panel, point_id) for point_id in missing]
            for done, future in enumerate(as_completed(futures), len(entries) + 1 - len(missing)):
                annual_id = future.result()
                if done <= 3 or done % 24 == 0 or done == len(entries):
                    print(f"C4 splits {splits[0]:03d}–{splits[-1]:03d}: {done}/{len(entries)} panels "
                          f"(last {annual_id}, {perf_counter() - started:.1f}s)", flush=True)

    data = pd.concat([pd.read_csv(checkpoint / f"{i:03d}.csv", float_precision="round_trip")
                      for i in entries], ignore_index=True)
    actual = pd.MultiIndex.from_frame(data[[*KEY, "setting"]])
    expected = set((split, i, setting)
                   for split in splits for i in entries for setting in SETTINGS)
    expected.update((audit_split, i, BASELINE) for i in entries)
    if (data.columns.tolist() != [*KEY, "setting", *TEXTURES] or actual.has_duplicates
            or set(actual) != expected or not np.isfinite(data[TEXTURES].to_numpy()).all()):
        raise ValueError(f"Invalid or incomplete point-stage texture results for {splits}")
    before = source.sort_values(KEY)[TEXTURES].to_numpy()
    after = data.loc[data.setting.eq(BASELINE)].sort_values(KEY)[TEXTURES].to_numpy()
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-11)
    audit = {"audit_split": audit_split, "verified_points": len(entries),
             "max_primary_absolute_difference": float(np.abs(after - before).max()),
             "elapsed_seconds": perf_counter() - started,
             **signature}
    _write_json_atomic(checkpoint / "audit.json", audit)
    print(f"C4 primary audit verified for split {audit_split:03d}: "
          f"max raw 3D-GLCM difference {audit['max_primary_absolute_difference']:.3g}", flush=True)
    return data.loc[~data.setting.eq(BASELINE)], audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-support", type=Path, required=True)
    parser.add_argument("--forest-cache", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--reference-checkpoints", type=Path,
                        help="Original primary native-spatial per-panel checkpoints. Defaults to SPATIAL/checkpoints.")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "c4_parameter_sensitivity")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "work" / "c4_native_checkpoints")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--splits", nargs="+", type=int, default=list(range(1, 101)))
    args = parser.parse_args()
    splits = sorted(set(args.splits))
    if not 1 <= splits[0] <= splits[-1] <= 100 or args.workers < 1:
        parser.error("Expected splits 1–100 and a positive worker count")
    args.reference_checkpoints = args.reference_checkpoints or args.spatial / "checkpoints"
    mapping, memberships = pd.read_csv(XYZ), pd.read_csv(OUTER)
    entries = read_support_manifest(args.raw_support, mapping)
    point_hash = sha256(args.raw_support / "point_support_manifest.json")
    baseline, transforms, provenance = validate_stage_inputs(
        splits, args.spatial, args.metadata, mapping, memberships, point_hash)
    batches = list(forest_batches(args.forest_cache, mapping, baseline, provenance))
    with single_writer(args.checkpoints):
        frames, audits = zip(*(rebuild_batch(cache, selected, args, entries, transforms, provenance, point_hash)
                               for cache, selected in batches), strict=True)
        summed = pd.concat(frames, ignore_index=True).sort_values(KEY)
        for setting, frame in summed.groupby("setting", sort=False):
            write_panel(frame[[*KEY, *TEXTURES]], args.output / f"{setting}_raw.csv.gz")
            print(f"Wrote {len(frame)} raw plot-stage rows for {setting}", flush=True)
        _write_json_atomic(args.output / "extraction_audit.json",
                           {"split_count": len(splits), "batches": list(audits)})


if __name__ == "__main__":
    main()
