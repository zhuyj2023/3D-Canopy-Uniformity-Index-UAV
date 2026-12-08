"""Local GLCM pairing each 3×3 reference window with a translated window."""
from dataclasses import replace

import numpy as np
from numba import njit

from local_glcm_kernel import _all_windows


COUNT_LOG_COUNT = np.array([n * np.log(n) if n else 0.0 for n in range(10)])
SHIFTED_ENTROPY_INCREMENT = np.diff(COUNT_LOG_COUNT)
LOG_NINE = np.log(9.)


def prepare_shifted_glcm(base_plan):
    """Keep occupied centers where the reference and all translated windows fit."""
    shape = base_plan.shape
    x = base_plan.centers // shape[1]
    y = base_plan.centers % shape[1]
    # Shifts are (1, 0), (1, 1), (0, 1), (-1, 1). Base-plan centres
    # already exclude the outermost row and column on either side.
    complete = (x >= 2) & (x < shape[0] - 2) & (y < shape[1] - 2)
    return replace(base_plan, centers=base_plan.centers[complete])


@njit(cache=True, nogil=True)
def _shifted_windows(image, width, centers, levels, difference_sq, hom_factor):
    """Summarize the four 9-pair matrices at each occupied center."""
    shifts = (width, width + 1, 1, -width + 1)
    relative = (-width - 1, -width, -width + 1, -1, 0, 1, width - 1, width, width + 1)
    reference = np.empty(9, dtype=np.int64)
    codes = np.empty(9, dtype=np.int64)
    asm, con, ent, hom = 0., 0., 0., 0.
    for center in centers:
        for p in range(9):
            reference[p] = image[center + relative[p]]
        for shift in shifts:
            equal_pairs = 0
            count_log_sum = 0.
            squared = 0.
            homogeneous = 0.
            start = center + shift
            for p in range(9):
                a = reference[p]
                b = np.int64(image[start + relative[p]])
                gap = abs(a - b)
                squared += difference_sq[gap]
                homogeneous += hom_factor[gap]
                code = a * levels + b
                previous = 0
                for q in range(p):
                    previous += codes[q] == code
                codes[p] = code
                equal_pairs += previous
                count_log_sum += SHIFTED_ENTROPY_INCREMENT[previous]
            asm += (9 + 2 * equal_pairs) / 81.
            con += squared / 9.
            ent += LOG_NINE - count_log_sum / 9.
            hom += homogeneous / 9.
    return np.array([asm, con, ent, hom]) / (4 * len(centers))


def _metrics(plan, within_centers, shifted_centers, values, gray_levels):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(plan.inverse) or not np.isfinite(values).all():
        raise ValueError('Expected a finite point-by-trait matrix on the prepared raster')
    if not isinstance(gray_levels, int) or not 2 <= gray_levels <= 1024:
        raise ValueError('Expected 2–1024 integer gray levels')
    if not len(shifted_centers):
        raise ValueError('The raster has no occupied center with four complete translated 3×3 windows')
    low, high = values.min(axis=0), values.max(axis=0)
    new = np.empty((values.shape[1], 4), dtype=np.float64)
    within = np.empty_like(new) if within_centers is not None else None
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
        width = plan.shape[1]
        levels = gray_levels + 1
        new[trait] = _shifted_windows(pixels, width, shifted_centers, levels, difference_sq, hom_factor)
        if within is not None:
            within[trait] = _all_windows(pixels, width, within_centers, levels, difference_sq, hom_factor)
    return within, new


def shifted_glcm_metrics_prepared(plan, values, gray_levels=256):
    """Return ASM, CON, ENT and HOM for each trait using 9-pair translations."""
    return _metrics(plan, None, plan.centers, values, gray_levels)[1]


def both_glcm_metrics_prepared(base_plan, shifted_plan, values, gray_levels=256):
    """Reuse one quantization/rasterization for the within and shifted modes."""
    if (shifted_plan.shape != base_plan.shape or shifted_plan.inverse is not base_plan.inverse
            or shifted_plan.cell_indices is not base_plan.cell_indices):
        raise ValueError('Expected shifted plan derived from the supplied base plan')
    return _metrics(base_plan, base_plan.centers, shifted_plan.centers, values, gray_levels)
