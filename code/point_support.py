"""Build and load the native fused-point cache."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


BANDS = ("blue", "green", "red", "redge", "nir")
TEXTURES = tuple(
    f"{band}_{metric}"
    for band in ("B", "G", "R", "RE", "NIR")
    for metric in ("mean", "var", "hom", "con", "dis", "ent", "sm", "cor")
)
BASE_FEATURES = (*BANDS, *TEXTURES)
SOURCE_COLUMNS = ("x", "y", "z", *BASE_FEATURES)
CACHE_VERSION = 1


@dataclass(eq=False)
class PointSupport:
    """One stage/plot support. XYZ remains float64 for projected coordinates."""

    annual_id: int
    plot_id: str
    stage: str
    xyz: np.ndarray
    base: np.ndarray
    source_row: np.ndarray
    origin: np.ndarray
    metadata: dict

    @property
    def point_count(self) -> int:
        return len(self.xyz)


def _write_json_atomic(path: Path, value: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def select_support_points(xyz: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Preserve every valid fused point and locate the plot-local grid origin."""
    if spacing != 0.:
        raise ValueError("The native cache uses full fused-point support with spacing zero")
    if not len(xyz):
        raise ValueError("Cannot form a point support without finite points")
    origin = xyz.min(axis=0)
    return np.arange(len(xyz)), origin


def _stage_plot_cache(job: tuple) -> dict:
    source, dest, mapping, archived, spacing = job
    source, dest = Path(source), Path(dest)
    source_size = source.stat().st_size
    if source_size != int(archived["bytes"]):
        raise ValueError(f"{source}: byte count does not match the package inventory")
    cache_keys = {
        "version": CACHE_VERSION,
        "source_file": str(mapping["source_file"]),
        "source_bytes": source_size,
        "source_sha256_manifest": str(archived["sha256"]),
        "spacing_m": spacing,
        "annual_id": int(mapping["ID"]),
        "plot_id": str(mapping["Plot_ID"]),
        "stage": str(mapping["S"]),
        "N": str(mapping["N"]),
        "V": str(mapping["V"]),
    }
    if dest.exists():
        with np.load(dest, allow_pickle=False) as cached:
            existing = json.loads(str(cached["meta"]))
        if all(existing.get(key) == val for key, val in cache_keys.items()):
            return existing

    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != cache_keys["source_sha256_manifest"]:
        raise ValueError(f"{source}: SHA-256 does not match the package inventory")
    raw = pd.read_csv(source, dtype=np.float64, usecols=list(SOURCE_COLUMNS))
    matrix = raw.loc[:, SOURCE_COLUMNS].to_numpy(dtype=float, copy=False)
    if len(matrix) != int(archived["rows"]):
        raise ValueError(f"{source}: expected {archived['rows']} points, got {len(matrix)}")
    valid = np.isfinite(matrix).all(axis=1)
    input_xyz = matrix[valid, :3]
    chosen, origin = select_support_points(input_xyz, spacing)
    pick = np.flatnonzero(valid)[chosen]
    available_xy = matrix[np.isfinite(matrix[:, :3]).all(axis=1), :2]
    xy_vmin, xy_vmax = available_xy.min(axis=0), available_xy.max(axis=0)
    metadata = dict(
        cache_keys,
        cache_file=dest.name,
        rows_raw=int(len(raw)),
        rows_all_48_finite=int(valid.sum()),
        rows_point_support=int(len(chosen)),
        occupied_xy_cells_0013=int(len(np.unique(np.floor(((available_xy - xy_vmin) / 0.013) + 1e-8).astype(np.int64), axis=0))),
        xy_bbox_min=xy_vmin.tolist(),
        xy_bbox_max=xy_vmax.tolist(),
        z_min_source=float(input_xyz[:, 2].min()),
        z_max_source=float(input_xyz[:, 2].max()),
    )
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(
                fh,
                xyz=matrix[pick, :3],
                base=matrix[pick, 3:],
                source_row=pick + 1,
                origin=origin,
                meta=np.array(json.dumps(metadata, ensure_ascii=False)),
            )
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return metadata


def prepare_point_support(
    reproduction_dir: Path | str,
    cache_dir: Path | str,
    spacing: float = 0.,
    workers: int = 1,
) -> pd.DataFrame:
    """Verify source files and cache the original fused points in their source order."""
    if spacing != 0.:
        raise ValueError("The native cache uses full fused-point support with spacing zero")
    root, cache = Path(reproduction_dir), Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_csv(root / "原始点表与小区对应.csv", dtype={"N": str, "V": str})
    archived = pd.read_csv(root / "原始融合点云清单.csv").set_index("path")
    if len(mapping) != 168 or mapping.duplicated(["Plot_ID", "S"]).any():
        raise ValueError("The point-to-plot crosswalk should contain 168 unique plot-stage rows")
    if set(mapping.source_file) != set(archived.index):
        raise ValueError("The point-to-plot crosswalk and raw inventory disagree")
    jobs = [
        (
            root / row["source_file"],
            cache / f"support_{int(row['ID']):03d}.npz",
            row,
            archived.loc[row["source_file"]].to_dict(),
            spacing,
        )
        for row in mapping.sort_values("ID").to_dict("records")
    ]
    entries = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, item in enumerate(pool.map(_stage_plot_cache, jobs), 1):
                entries.append(item)
                if index % 12 == 0 or index == len(jobs):
                    print(f"Cached {index}/{len(jobs)} point supports", flush=True)
    else:
        for index, job in enumerate(jobs, 1):
            entries.append(_stage_plot_cache(job))
            if index % 12 == 0 or index == len(jobs):
                print(f"Cached {index}/{len(jobs)} point supports", flush=True)
    _write_json_atomic(
        cache / "point_support_manifest.json",
        {
            "version": CACHE_VERSION,
            "xy_spacing_m": spacing,
            "method": "All points with finite source columns",
            "extent": "Individual fused point extents; no independent plot polygons or ground normalization",
            "entries": entries,
        },
    )
    return pd.DataFrame(entries)


def load_one_support(path: Path | str) -> PointSupport:
    with np.load(Path(path), allow_pickle=False) as cached:
        metadata = json.loads(str(cached["meta"]))
        return PointSupport(
            annual_id=metadata["annual_id"],
            plot_id=metadata["plot_id"],
            stage=metadata["stage"],
            xyz=cached["xyz"],
            base=cached["base"],
            source_row=cached["source_row"],
            origin=cached["origin"],
            metadata=metadata,
        )
