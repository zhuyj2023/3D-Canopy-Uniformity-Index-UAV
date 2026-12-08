"""Pack the existing fold-specific RFs for exact, memory-mapped native-point inference."""

from pathlib import Path
import json

import numpy as np
from numba import njit


TRAITS = ("AGB", "PNC", "LCC")
MEMBERS = ("ideal", "greedy_x", "greedy_xy", "qbc", "irdm")
ARRAY_DTYPES = {
    "feature": np.int16, "left": np.int16, "right": np.int16,
    "threshold": np.float64, "value": np.float64,
}


@njit(cache=True, nogil=True)
def tree_ensemble(x, feature, left, right, threshold, value, roots, weights):
    """Use the saved float64 thresholds and scikit-learn's float32 inputs."""
    n = len(x)
    prediction = np.zeros(n, dtype=np.float64)
    block_size = 16384
    partial = np.empty(block_size, dtype=np.float64)
    for begin in range(0, n, block_size):
        end = min(n, begin + block_size)
        for member in range(roots.shape[0]):
            partial[:end - begin] = 0.0
            for tree in range(roots.shape[1]):
                root = roots[member, tree]
                for row in range(begin, end):
                    node = root
                    while left[node] >= 0:
                        incoming = x[row, feature[node]]
                        if incoming <= threshold[node]:
                            node = root + left[node]
                        else:
                            node = root + right[node]
                    partial[row - begin] += value[node]
            for row in range(begin, end):
                prediction[row] += weights[member] * (partial[row - begin] / roots.shape[1])
    return prediction


class ForestCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        fields = [*ARRAY_DTYPES, "roots", "weights", "folds"]
        self.arrays = {f: np.load(self.directory / f"{f}.npy", mmap_mode="r") for f in fields}
        self.design = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))

    def predict(self, matrices, split, annual_id):
        fold = self.arrays["folds"][split - 1, annual_id - 1]
        a = self.arrays
        return np.column_stack([
            tree_ensemble(x, *(a[k] for k in ARRAY_DTYPES), a["roots"][split - 1, fold, j],
                          a["weights"][split - 1, fold, j])
            for j, x in enumerate(matrices)
        ])
