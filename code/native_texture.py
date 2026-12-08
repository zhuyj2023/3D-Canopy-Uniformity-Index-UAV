"""Nonperiodic co-occurrence metrics on the native 3D voxel grid.

The input points and their trait maps are shared by all methods. Only
occupied-to-occupied links and edge exclusions are cached. Background counts
are derived from the occupied histogram and the number of in-grid pairs.
"""

from dataclasses import dataclass
from math import prod

import numpy as np
from numba import njit

METRICS = ("ASM", "CON", "ENT", "HOM")
DIRECTIONS_3D = (
    (1, 0, 0), (1, 1, 0), (0, 1, 0), (-1, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (-1, 1, 1),
    (-1, 0, 1), (-1, -1, 1), (0, -1, 1), (1, -1, 1),
)


TRAITS = ("AGB", "PNC", "LCC", "CGI3")


@dataclass(eq=False)
class DirectionLinks:
    left: np.ndarray
    right: np.ndarray
    invalid_outgoing: np.ndarray
    invalid_incoming: np.ndarray
    total: int


@dataclass(eq=False)
class GridGeometry:
    shape: tuple[int, ...]
    inverse: np.ndarray
    count: np.ndarray
    directions: tuple[DirectionLinks, ...]


@njit(cache=True, nogil=True)
def _find_links(ids, coordinates, sizes, offset, shift):
    """Find occupied neighbors by scanning two monotone cell-ID sequences."""
    n = len(ids)
    left = np.empty(n, dtype=np.int32)
    right = np.empty(n, dtype=np.int32)
    invalid_outgoing = np.empty(n, dtype=np.int32)
    invalid_incoming = np.empty(n, dtype=np.int32)
    lcount, outcount, incount = 0, 0, 0
    j = 0
    for i in range(n):
        outgoing, incoming = True, True
        for d in range(len(sizes)):
            target = coordinates[i, d] + offset[d]
            source = coordinates[i, d] - offset[d]
            outgoing = outgoing and 0 <= target < sizes[d]
            incoming = incoming and 0 <= source < sizes[d]
        if not incoming:
            invalid_incoming[incount] = i
            incount += 1
        if not outgoing:
            invalid_outgoing[outcount] = i
            outcount += 1
            continue
        neighbor = ids[i] + shift
        while j < n and ids[j] < neighbor:
            j += 1
        if j < n and ids[j] == neighbor:
            left[lcount] = i
            right[lcount] = j
            lcount += 1
    return (
        left[:lcount].copy(), right[:lcount].copy(),
        invalid_outgoing[:outcount].copy(), invalid_incoming[:incount].copy(),
    )


def _grid_shape_and_positions(points, spacings):
    relative = (points - points.min(axis=0)) / spacings
    # Pad the local extent and use the same tolerance for points near cell edges.
    shape = tuple(map(int, np.ceil(relative.max(axis=0) - 1e-8).astype(np.int64) + 1))
    positions = np.floor(relative + 1e-8).astype(np.int64)
    return shape, positions


def _grid(points, spacings, directions):
    shape, positions = _grid_shape_and_positions(points, spacings)
    ids, inverse, count = np.unique(
        np.ravel_multi_index(positions.T, shape), return_inverse=True, return_counts=True,
    )
    occupied_coords = np.column_stack(np.unravel_index(ids, shape))
    sizes = np.asarray(shape, dtype=np.int64)
    strides = np.asarray([prod(shape[i + 1:]) for i in range(len(shape))], dtype=np.int64)
    links = []
    for direction in directions:
        offset = np.asarray(direction, dtype=np.int64)
        edges = _find_links(ids, occupied_coords, sizes, offset, int(offset @ strides))
        total = prod(max(0, extent - abs(step)) for extent, step in zip(shape, direction))
        links.append(DirectionLinks(*edges, total))
    return GridGeometry(shape, inverse.astype(np.int32), count, tuple(links))


class NativeGeometry:
    def __init__(self, xyz, spacing_xy=0.013, spacing_z=0.01):
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("Expected at least one point with three finite coordinates")
        spacing = np.array([spacing_xy, spacing_xy, spacing_z], dtype=float)
        if not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("Expected positive finite voxel spacings")
        self.point_count = len(xyz)
        shape, positions = _grid_shape_and_positions(xyz[:, :2], spacing[:2])
        xy_ids = np.ravel_multi_index(positions.T, shape)
        self.xy_occupancy = len(np.unique(xy_ids)) / prod(shape)
        self.grid_3d = _grid(xyz, spacing, DIRECTIONS_3D)


@njit(cache=True, nogil=True)
def _direction_texture(gray, histogram, left, right, invalid_out, invalid_in, total, use_background,
                       contrast, homogeneity):
    levels = len(histogram)
    counts = np.zeros(levels * levels, dtype=np.int64)
    if use_background:
        counts[0] = total - 2 * len(gray) + len(invalid_out) + len(invalid_in) + len(left)
        for g in range(1, levels):
            counts[g * levels] = histogram[g]
            counts[g] = histogram[g]
        for i in invalid_out:
            counts[gray[i] * levels] -= 1
        for i in invalid_in:
            counts[gray[i]] -= 1
        for i in range(len(left)):
            a, b = gray[left[i]], gray[right[i]]
            counts[a * levels] -= 1
            counts[b] -= 1
            counts[a * levels + b] += 1
    else:
        for i in range(len(left)):
            counts[gray[left[i]] * levels + gray[right[i]]] += 1

    asm, con, ent, hom = 0., 0., 0., 0.
    pairs_observed = 0
    for i in range(len(counts)):
        count = counts[i]
        if count < 0:
            raise ValueError("Negative co-occurrence count")
        if count:
            p = count / total
            pairs_observed += count
            asm += p * p
            con += p * contrast[i]
            ent -= p * np.log(p)
            hom += p * homogeneity[i]
    if pairs_observed != total:
        raise ValueError("Co-occurrence counts do not match the declared pair total")
    return asm, con, ent, hom


def _voxel_gray(quantized, grid):
    sums = np.bincount(grid.inverse, weights=quantized, minlength=len(grid.count))
    return np.rint(sums / grid.count).astype(np.int32)


def _texture(gray, grid, include_empty, factors):
    levels = int(gray.max()) + 1
    if levels not in factors:
        axis = np.arange(levels, dtype=float)
        contrast = ((axis[:, None] - axis[None, :]) ** 2).ravel()
        factors[levels] = contrast, 1.0 / (1.0 + contrast)
    contrast, homogeneity = factors[levels]
    histogram = np.bincount(gray, minlength=levels)
    result = []
    for direction in grid.directions:
        total = direction.total if include_empty else len(direction.left)
        if total:
            result.append(_direction_texture(
                gray, histogram, direction.left, direction.right,
                direction.invalid_outgoing, direction.invalid_incoming, total,
                include_empty, contrast, homogeneity,
            ))
    return np.mean(result, axis=0) if result else np.full(len(METRICS), np.nan)


def native_features(geometry, values, gray_levels=256):
    """Compute mean directional ASM, CON, ENT and HOM for each trait."""
    if not isinstance(gray_levels, int) or not 2 <= gray_levels <= 1024:
        raise ValueError("Expected 2?1024 integer gray levels")
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (geometry.point_count, len(TRAITS)) or not np.isfinite(values).all():
        raise ValueError(f"Expected one finite point-predicted value per point and trait in {TRAITS}")
    factors = {}
    output = {}
    for col, trait in enumerate(TRAITS):
        vals = values[:, col]
        low, high = vals.min(), vals.max()
        quantized = (1 + np.rint((gray_levels - 1) * ((vals - low) / (high - low))).astype(np.int32)
                     if high > low else np.ones(len(vals), dtype=np.int32))
        gray = _voxel_gray(quantized, geometry.grid_3d)
        features = _texture(gray, geometry.grid_3d, True, factors)
        output.update((f"3D__{trait}_{metric}", float(value)) for metric, value in zip(METRICS, features))
    return output
