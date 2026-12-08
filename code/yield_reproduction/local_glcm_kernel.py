"""Plot summaries of four-direction 3×3 local GLCM on predicted trait maps."""
from dataclasses import dataclass

import numpy as np
from numba import njit


# Row-major positions of the directed unit-offset pairs inside a full window.
# Axis order agrees with the native plot-local X/Y raster.
PAIR_SOURCES = np.array([
    [0, 1, 2, 3, 4, 5],   # (1, 0)
    [0, 1, 3, 4, 0, 0],   # (1, 1)
    [0, 1, 3, 4, 6, 7],   # (0, 1)
    [3, 4, 6, 7, 0, 0],   # (-1, 1)
], dtype=np.int64)
PAIR_DESTINATIONS = np.array([
    [3, 4, 5, 6, 7, 8],
    [4, 5, 7, 8, 0, 0],
    [1, 2, 4, 5, 7, 8],
    [1, 2, 4, 5, 0, 0],
], dtype=np.int64)
PAIR_COUNT = np.array([6, 4, 6, 4], dtype=np.int64)
LOG_PAIR_COUNT = np.log(PAIR_COUNT)
N_LOG_N = np.array([n * np.log(n) if n else 0.0 for n in range(7)])
ENTROPY_INCREMENT = np.diff(N_LOG_N)


@dataclass(frozen=True)
class LocalGLCMPlan:
    shape: tuple[int, int]
    inverse: np.ndarray
    cell_indices: np.ndarray
    counts: np.ndarray
    centers: np.ndarray

    @property
    def n_centers(self):
        return len(self.centers)


def prepare_local_glcm(xyz, spacing_xy=0.013):
    """Match the native XY raster and find complete windows on occupied centers."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] not in (2, 3) or len(xyz) == 0 or not np.isfinite(xyz).all():
        raise ValueError('Expected at least one finite XY or XYZ point')
    if not np.isfinite(spacing_xy) or spacing_xy <= 0:
        raise ValueError('Expected positive finite XY spacing')
    points = xyz[:, :2]
    relative = (points - points.min(axis=0)) / float(spacing_xy)
    shape = tuple(map(int, np.ceil(relative.max(axis=0) - 1e-8).astype(np.int64) + 1))
    positions = np.floor(relative + 1e-8).astype(np.int64)
    occupied, inverse, counts = np.unique(
        np.ravel_multi_index(positions.T, shape), return_inverse=True, return_counts=True,
    )
    row_ids, column_ids = occupied // shape[1], occupied % shape[1]
    complete = (row_ids > 0) & (row_ids < shape[0] - 1) & (column_ids > 0) & (column_ids < shape[1] - 1)
    return LocalGLCMPlan(shape, inverse, occupied, counts, occupied[complete])


@njit(cache=True, nogil=True)
def _all_windows(image, width, centers, levels, difference_sq, hom_factor):
    """Accumulate normalized direction metrics over all occupied valid centers."""
    window = np.empty(9, dtype=np.int64)
    codes = np.empty(6, dtype=np.int64)
    asm, con, ent, hom = 0., 0., 0., 0.
    for center in centers:
        for row in range(3):
            start = center + (row - 1) * width - 1
            for col in range(3):
                window[3 * row + col] = image[start + col]

        for direction in range(4):
            total = PAIR_COUNT[direction]
            equal_pairs = 0
            count_log_sum = 0.
            squared = 0.
            homogeneous = 0.
            for n in range(total):
                a = window[PAIR_SOURCES[direction, n]]
                b = window[PAIR_DESTINATIONS[direction, n]]
                gap = abs(a - b)
                squared += difference_sq[gap]
                homogeneous += hom_factor[gap]
                code = a * levels + b
                previous = 0
                for p in range(n):
                    previous += codes[p] == code
                codes[n] = code
                equal_pairs += previous
                count_log_sum += ENTROPY_INCREMENT[previous]
            # An occurrence whose prior count is c adds 2*c+1 to sum(count**2).
            asm += (total + 2 * equal_pairs) / (total * total)
            con += squared / total
            ent += LOG_PAIR_COUNT[direction] - count_log_sum / total
            hom += homogeneous / total
    return np.array([asm, con, ent, hom]) / (4 * len(centers))


def local_glcm_metrics_prepared(plan, values, gray_levels=256):
    """Return one row of ASM, CON, ENT, HOM means per point-level trait.

    Quantize each plot-stage trait at points with the archived native min–max
    convention, round the average quantized point value in each occupied cell,
    and include empty raster cells as level zero in all local pairs. The
    complete 3×3 window advances by one pixel over occupied center cells.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(plan.inverse) or not np.isfinite(values).all():
        raise ValueError('Expected a finite point-by-trait matrix on the prepared raster')
    if not isinstance(gray_levels, int) or not 2 <= gray_levels <= 1024:
        raise ValueError('Expected 2–1024 integer gray levels')
    if not plan.n_centers:
        raise ValueError('The raster has no occupied center with a complete 3×3 window')
    low, high = values.min(axis=0), values.max(axis=0)
    result = np.empty((values.shape[1], 4), dtype=np.float64)
    pixels = np.zeros(np.prod(plan.shape), dtype=np.int16)
    difference_sq = np.square(np.arange(gray_levels + 1, dtype=np.float64))
    hom_factor = 1.0 / (1.0 + difference_sq)
    for trait in range(values.shape[1]):
        if high[trait] > low[trait]:
            gray = 1 + np.rint((gray_levels - 1) * ((values[:, trait] - low[trait]) / (high[trait] - low[trait])))
        else:
            gray = np.ones(len(values), dtype=np.float64)
        sums = np.bincount(plan.inverse, weights=gray, minlength=len(plan.counts))
        pixels[plan.cell_indices] = np.rint(sums / plan.counts).astype(np.int16)
        result[trait] = _all_windows(pixels, plan.shape[1], plan.centers, gray_levels + 1, difference_sq, hom_factor)
    return result


def local_glcm_metrics(xyz, values, gray_levels=256):
    """Compute local texture for a single plot-stage point array."""
    return local_glcm_metrics_prepared(prepare_local_glcm(xyz), values, gray_levels)
