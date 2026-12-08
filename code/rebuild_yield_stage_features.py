"""Rebuild the matched 2D texture columns and assemble the Figure 7 feature panel."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "yield_reproduction"))

import local_glcm_kernel
import shifted_window_glcm
from build_unified_yield_cgi import write_csv
from point_support import _write_json_atomic, load_one_support
from result_paths import ROOT
from unified_native_forests import SharedCPUForest, SharedOpenCLForest, sha256, standardized_points
from unified_native_spatial import (
    GEOMETRY, HEIGHTS, METRICS, OUTER, REFERENCE_STAGES, TEXTURES, TRAITS, XYZ,
    read_metadata, read_support_manifest, single_writer,
)


KEY = ["split", "ID", "Plot_ID", "S", "partition"]
POINT_KEY = ["split", "ID"]
SHIFTED = [f"SHIFT2D__{trait}_{metric}" for trait in TRAITS for metric in METRICS]
PANEL = [*KEY, "yield", "yield_pred", "CGI3", *HEIGHTS, *GEOMETRY, *TEXTURES]
CENTER_COUNT = "SHIFT2D_center_count"
_worker = None


def initialize_worker(cache, raw_support, splits, transforms, checkpoint, backend):
    global _worker
    forest_class = SharedOpenCLForest if backend == "gpu" else SharedCPUForest
    forest = forest_class(cache)
    indices = [(forest.design["splits"].index(split) + 1, split) for split in splits]
    _worker = forest, raw_support, indices, transforms, checkpoint, backend


def rebuild_point_panel(annual_id):
    """Infer the split-specific point attributes and calculate translated-window textures."""
    forest, raw_support, indices, transforms, checkpoint, backend = _worker
    support = load_one_support(raw_support / f"support_{annual_id:03d}.npz")
    base_plan = local_glcm_kernel.prepare_local_glcm(support.xyz)
    plan = shifted_window_glcm.prepare_shifted_glcm(base_plan)
    if plan.n_centers < 1:
        raise ValueError(f"Plot-stage {annual_id} has no occupied center with four complete translated windows")
    points = standardized_points(support, forest.design["scaling"], order="F" if backend == "gpu" else "C")
    rows = []
    for index, split in indices:
        predicted = forest.predict_points(points, index, annual_id)
        mean, sd, weight = transforms[split]
        values = np.column_stack((predicted, ((predicted - mean) / sd) @ weight))
        metrics = shifted_window_glcm.shifted_glcm_metrics_prepared(plan, values)
        if metrics.shape != (len(TRAITS), len(METRICS)) or not np.isfinite(metrics).all():
            raise ValueError(f"Invalid matched texture in split {split}, plot-stage {annual_id}")
        rows.append((split, annual_id, plan.n_centers, *metrics.ravel()))
    write_csv(pd.DataFrame(rows, columns=[*POINT_KEY, CENTER_COUNT, *SHIFTED]),
              checkpoint / f"{annual_id:03d}.csv")
    return annual_id


def standardize_shifted(frame):
    """Apply separate development-plot sample statistics to each split and stage."""
    for (split, stage), group in frame.groupby(["split", "S"], sort=False):
        training = group.loc[group.partition.eq("train"), SHIFTED]
        mean, sd = training.mean(), training.std(ddof=1)
        if len(training) != 39 or not np.isfinite(mean).all():
            raise ValueError(f"Expected 39 finite development panels in split {split}, stage {stage}")
        applied_sd = sd.mask(sd.le(1e-12) | ~np.isfinite(sd), 1.0)
        frame.loc[group.index, SHIFTED] = (group[SHIFTED] - mean) / applied_sd
        if frame.loc[training.index, SHIFTED].mean().abs().max() > 5e-10:
            raise ValueError(f"Unexpected standardized development mean in split {split}, stage {stage}")
    return frame


def assemble_batch(checkpoint, baseline):
    split_ids = set(baseline)
    textures = []
    for annual_id in range(1, 169):
        values = pd.read_csv(checkpoint / f"{annual_id:03d}.csv", float_precision="round_trip")
        if (values.columns.tolist() != [*POINT_KEY, CENTER_COUNT, *SHIFTED]
                or not values.ID.eq(annual_id).all() or values.split.duplicated().any()
                or set(values.split) != split_ids or values[CENTER_COUNT].nunique() != 1
                or values[CENTER_COUNT].iloc[0] < 1 or not np.isfinite(values[SHIFTED].to_numpy()).all()):
            raise ValueError(f"Invalid shifted-window results for plot-stage {annual_id}")
        textures.append(values.drop(columns=CENTER_COUNT))
    shifted = pd.concat(textures, ignore_index=True)
    base = pd.concat(baseline.values(), ignore_index=True)
    panel = base[PANEL].merge(shifted, on=POINT_KEY, how="inner", validate="one_to_one")
    panel = panel.sort_values(POINT_KEY).reset_index(drop=True)
    if len(panel) != len(base) or panel.duplicated(["split", "Plot_ID", "S"]).any():
        raise ValueError("Rebuilt textures do not align one-to-one with the split-stage inputs")
    counts = panel.groupby(["split", "S", "partition"]).size().unstack()
    if not counts.train.eq(39).all() or not counts.test.eq(17).all():
        raise ValueError("Expected 39 development and 17 test plots in each split and stage")
    return standardize_shifted(panel)


def validate_stage_inputs(splits, spatial, metadata, mapping, memberships, point_hash):
    baseline, transforms, provenance = {}, {}, {}
    for split in splits:
        source, transforms[split], meta_hash = read_metadata(split, metadata, mapping, memberships)
        folder = spatial / "by_split" / f"{split:03d}"
        stage_file = folder / "stage_features.csv"
        stage = pd.read_csv(stage_file, float_precision="round_trip").sort_values("ID").reset_index(drop=True)
        pd.testing.assert_frame_equal(stage[source.columns], source.sort_values("ID").reset_index(drop=True))
        trace = folder / "inputs.json"
        if not trace.is_file():
            trace = folder / "snapshot_provenance.json"
        record = json.loads(trace.read_text(encoding="utf-8"))
        if record["point_manifest_sha256"] != point_hash or record["metadata_sha256"] != meta_hash:
            raise ValueError(f"Spatial features in split {split} came from different raw points or CGI metadata")
        stage_hash = sha256(stage_file)
        archived_hash = record.get("tables_sha256", {}).get("stage_features.csv", stage_hash)
        if stage_hash != archived_hash:
            raise ValueError(f"Archived spatial feature checksum mismatch for split {split}")
        baseline[split] = stage
        provenance[split] = {"stage_sha256": stage_hash, "model_sha256": record["model_sha256"],
                             "metadata_sha256": meta_hash}
    return baseline, transforms, provenance


def forest_batches(forest_cache, mapping, baseline, provenance):
    panels = mapping.sort_values("ID")[["Plot_ID", "S"]].values.tolist()
    pending = set(baseline)
    for cache in sorted(forest_cache.iterdir()):
        metadata = cache / "metadata.json"
        if not metadata.is_file():
            continue
        design = json.loads(metadata.read_text(encoding="utf-8"))
        splits = sorted(split for split in pending.intersection(design["splits"])
                        if design["model_sha256"][str(split)] == provenance[split]["model_sha256"])
        if not splits:
            continue
        if design["panels"] != panels:
            raise ValueError(f"Packed forest point-stage order differs from the input manifest in {cache}")
        folds = np.load(cache / "folds.npy", allow_pickle=False)
        for split in splits:
            np.testing.assert_array_equal(baseline[split].inner_fold.to_numpy(), folds[design["splits"].index(split)])
        yield cache, splits
        pending.difference_update(splits)
    if pending:
        raise ValueError(f"No packed forest with matching spatial provenance for splits {sorted(pending)}")


def rebuild_batch(cache, splits, raw_support, entries, baseline, transforms, provenance,
                  backend, workers, scratch, point_hash):
    signature = {
        "splits": splits, "backend": backend, "point_manifest_sha256": point_hash,
        "packed_metadata_sha256": sha256(cache / "metadata.json"),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), Path(local_glcm_kernel.__file__), Path(shifted_window_glcm.__file__))},
        "inputs": {str(split): provenance[split] for split in splits},
    }
    tag = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    checkpoint = scratch / f"{min(splits):03d}_{max(splits):03d}_{tag}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(checkpoint / "inputs.json", signature)
    missing = [i for i in entries if not (checkpoint / f"{i:03d}.csv").is_file()]
    missing.sort(key=lambda annual_id: entries[annual_id]["rows_point_support"], reverse=True)
    if missing:
        settings = (cache, raw_support, splits, {split: transforms[split] for split in splits}, checkpoint, backend)
        with ProcessPoolExecutor(max_workers=min(workers, len(missing)), initializer=initialize_worker,
                                 initargs=settings) as pool:
            futures = [pool.submit(rebuild_point_panel, point_id) for point_id in missing]
            for done, future in enumerate(as_completed(futures), 169 - len(missing)):
                annual_id = future.result()
                if done == 1 or done % 24 == 0 or done == 168:
                    print(f"Split batch {min(splits):03d}–{max(splits):03d}, {done}/168 panels (latest {annual_id})",
                          flush=True)
    return assemble_batch(checkpoint, {split: baseline[split] for split in splits})


def write_panel(panel, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.part")
    try:
        panel.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n",
                     compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-support", type=Path, required=True, help="Native point support from prepare_unified_native_support.py")
    parser.add_argument("--forest-cache", type=Path, required=True, help="Packed forest batches from unified_native_spatial.py")
    parser.add_argument("--metadata", type=Path, required=True, help="CGI metadata directory with by_split/")
    parser.add_argument("--spatial", type=Path, required=True, help="Spatial output directory with by_split/")
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "plot_stage_features.csv.gz")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "work" / "shifted_window_checkpoints")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--splits", type=int, nargs="+", default=list(range(1, 101)))
    args = parser.parse_args()
    splits = sorted(set(args.splits))
    if args.workers < 1 or splits[0] < 1 or splits[-1] > 100:
        parser.error("Expected splits between 1 and 100 and a positive worker count")
    if not args.output.name.endswith(".csv.gz"):
        parser.error("--output must end in .csv.gz")
    mapping, memberships = pd.read_csv(XYZ), pd.read_csv(OUTER)
    if set(mapping.ID) != set(range(1, 169)) or set(mapping.S) != REFERENCE_STAGES:
        raise ValueError("Expected 168 fused point panels at V6, V12 and R2")
    entries = read_support_manifest(args.raw_support, mapping)
    point_hash = sha256(args.raw_support / "point_support_manifest.json")
    baseline, transforms, provenance = validate_stage_inputs(
        splits, args.spatial, args.metadata, mapping, memberships, point_hash)
    batches = list(forest_batches(args.forest_cache, mapping, baseline, provenance))
    with single_writer(args.checkpoints):
        frames = [rebuild_batch(cache, group, args.raw_support, entries, baseline, transforms, provenance,
                                args.backend, args.workers, args.checkpoints, point_hash)
                  for cache, group in batches]
        panel = pd.concat(frames, ignore_index=True).sort_values(POINT_KEY)
        write_panel(panel, args.output)
    print(f"Wrote {len(panel)} plot-stage records for {len(splits)} split(s) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
