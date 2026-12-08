"""Reconstruct the trained vegetation-index and spectral texture predictors at each fused point."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from point_support import BASE_FEATURES, PointSupport


VI_NAMES = frozenset({
    "CIgreen", "NDVI", "NIRv", "WDRVI", "PSSRa", "SAVI",
    "EVI2", "EVI", "RDVI", "PSND", "MSRre", "NDRE", "MCARI2", "MCARI2_standard",
    "MTVI2", "CIre", "CVI", "GLI", "LCI", "ND570", "TCARI", "OSAVI", "ARI_green_rededge",
    "TCARI/OSAVI", "CSRI", "ARI", "ARI_GR", "ARI_GR_reciprocal", "GR_reciprocal_difference",
    "VARI", "CRI2", "MTCI", "mNDblue",
})
BASE_COLS = {name: i for i, name in enumerate(BASE_FEATURES)}


def _vegetation_formula(name: str, blue, green, red, redge, nir) -> np.ndarray:
    def tcari():
        return 3 * ((redge - red) - 0.2 * (redge - green) * (redge / red))

    def osavi():
        return 1.16 * (nir - red) / (nir + red + 0.16)

    def mod_tri_den():
        return np.sqrt((2 * nir + 1) ** 2 - (6 * nir - 5 * np.sqrt(red)) - 0.5)

    def green_red_reciprocal():
        return 1 / green - 1 / red

    formulas = {
        "CIgreen": lambda: nir / green - 1,
        "NDVI": lambda: (nir - red) / (nir + red),
        "NIRv": lambda: nir * ((nir - red) / (nir + red)),
        "WDRVI": lambda: (0.1 * nir - red) / (0.1 * nir + red),
        "PSSRa": lambda: nir / red,
        "SAVI": lambda: 1.5 * (nir - red) / (nir + red + 0.5),
        "EVI2": lambda: 2.5 * (nir - red) / (nir + 2.4 * red + 1),
        "EVI": lambda: 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1),
        "RDVI": lambda: (nir - red) / np.sqrt(nir + red),
        "PSND": lambda: (nir - blue) / (nir + blue),
        "MSRre": lambda: (nir / redge - 1) / np.sqrt(nir / redge + 1),
        "NDRE": lambda: (nir - redge) / (nir + redge),
        # The unmodified historical column used the first-term-only 1.5
        # factor. The standard variant is available under a distinct name.
        "MCARI2": lambda: (1.5 * (2.5 * (nir - red)) - 1.3 * (nir - green)) / mod_tri_den(),
        "MCARI2_standard": lambda: 1.5 * (2.5 * (nir - red) - 1.3 * (nir - green)) / mod_tri_den(),
        "MTVI2": lambda: 1.5 * (1.2 * (nir - green) - 2.5 * (red - green)) / mod_tri_den(),
        "CIre": lambda: nir / redge - 1,
        "CVI": lambda: nir * red / green**2,
        "GLI": lambda: (2 * green - red - blue) / (2 * green + red + blue),
        "LCI": lambda: (nir - redge) / (nir + red),
        "ND570": lambda: (redge - green) / (redge + green),
        "TCARI": tcari,
        "OSAVI": osavi,
        "TCARI/OSAVI": lambda: tcari() / osavi(),
        "CSRI": lambda: redge / green,
        "ARI": green_red_reciprocal,
        "ARI_GR": green_red_reciprocal,
        "ARI_GR_reciprocal": green_red_reciprocal,
        "GR_reciprocal_difference": green_red_reciprocal,
        "ARI_green_rededge": lambda: 1 / green - 1 / redge,
        "VARI": lambda: (green - red) / (green + red - blue),
        "CRI2": lambda: 1 / green - 1 / redge,
        "MTCI": lambda: (nir - redge) / (redge - red),
        "mNDblue": lambda: (blue - redge) / (blue + nir),
    }
    return formulas[name]()


@lru_cache(maxsize=8192)
def _texture_pair(name: str) -> tuple[str, str, str]:
    matches = [
        (name[:index], operator, name[index + 1:])
        for index, operator in enumerate(name)
        if operator in ("-", "/", "n")
        and name[:index] in BASE_COLS
        and name[index + 1:] in BASE_COLS
    ]
    if len(matches) != 1:
        raise KeyError(f"Cannot uniquely derive archived point-level feature {name!r}")
    return matches[0]


def build_point_predictors(support: PointSupport, feature_names) -> np.ndarray:
    """Return float64 matrix in the requested model order.

    Nonfinite derived values remain nonfinite so any imputation can use the
    fitted training model's policy. No test-plot statistics are learned here.
    """
    output = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for name in feature_names:
            if name in BASE_COLS:
                result = support.base[:, BASE_COLS[name]]
            elif name in VI_NAMES:
                result = _vegetation_formula(name, *support.base[:, :5].T)
            else:
                left, op, right = _texture_pair(name)
                a, b = support.base[:, BASE_COLS[left]], support.base[:, BASE_COLS[right]]
                if op == "-":
                    result = a - b
                elif op == "/":
                    result = a / b
                else:
                    result = (a - b) / (a + b)
            output.append(result)
    return np.column_stack(output) if output else np.empty((support.point_count, 0))
