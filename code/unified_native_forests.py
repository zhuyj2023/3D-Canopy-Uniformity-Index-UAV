"""Pack variable RF+mRMR feature subsets for exact native-point inference."""

from collections import defaultdict
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from native_forests import ARRAY_DTYPES, MEMBERS, TRAITS, ForestCache
from native_opencl import OpenCLForest
from point_support import _write_json_atomic
from point_predictors import build_point_predictors


SCHEMA = 1
TREE_FIELDS = {
    "feature": "feature", "left": "children_left", "right": "children_right",
    "threshold": "threshold", "value": "value",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_paths(model_dir, splits):
    return {split: model_dir / f"split_{split:03d}.joblib" for split in splits}


def pack_models(models, crosswalk, directory):
    """Combine each tree's model-local input indices with exact scaler parameters."""
    packed = directory / "metadata.json"
    source = {str(split): sha256(path) for split, path in models.items()}
    expected = np.arange(1, 169)
    crosswalk = crosswalk.sort_values("ID")
    keys = ["Plot_ID", "S"]
    if not np.array_equal(crosswalk.ID, expected) or crosswalk.duplicated(keys).any():
        raise ValueError("Invalid 168-panel point crosswalk")
    panel_index = pd.MultiIndex.from_frame(crosswalk[keys])
    panels = crosswalk[keys].values.tolist()
    if packed.exists():
        meta = json.loads(packed.read_text(encoding="utf-8"))
        if meta["schema"] != SCHEMA or meta["model_sha256"] != source or meta["panels"] != panels:
            raise ValueError(f"Packed model inputs changed. Use a fresh cache directory: {directory}")
        return meta

    n_trees = 16
    shapes = (len(models), 4, len(TRAITS), len(MEMBERS), n_trees)
    roots = np.empty(shapes, dtype=np.int64)
    weights = np.empty(shapes[:-1], dtype=np.float64)
    folds = np.empty((len(models), len(expected)), dtype=np.int8)
    inputs = {}
    nodes = {k: [] for k in TREE_FIELDS}
    root = 0
    for index, (split, path) in enumerate(models.items()):
        bundle = joblib.load(path)
        panel = bundle["panel"].set_index(keys).reindex(panel_index)
        fold = panel.inner_fold.to_numpy()
        if (bundle["split"] != split or (fold == 0).sum() != 51 or not np.isin(fold, [0, 1, 2, 3]).all()
                or not np.array_equal(panel.partition.eq("test"), fold == 0)):
            raise ValueError(f"Invalid model bundle or point-panel partition for split {split}")
        folds[index] = fold
        part = {k: [] for k in TREE_FIELDS}
        for f, targets in [(0, bundle["targets"]), *sorted(bundle["inner_models"].items())]:
            for t, trait in enumerate(TRAITS):
                model = targets[trait]
                if tuple(model["members"]) != MEMBERS:
                    raise ValueError(f"Unexpected AL members for split {split}, fold {f}, target {trait}")
                means, scales = model["scaler"].mean_, model["scaler"].scale_
                if not np.isfinite(means).all() or not np.isfinite(scales).all() or (scales <= 0).any():
                    raise ValueError(f"Invalid predictor scaling for split {split}, fold {f}, target {trait}")
                local = np.asarray([inputs.setdefault((name, float(mean), float(scale)), len(inputs))
                                    for name, mean, scale in zip(model["features"], means, scales, strict=True)])
                if not len(local) or local.max() > np.iinfo(np.int16).max:
                    raise ValueError("Number of input features outside the forest packing range")
                for m, member in enumerate(MEMBERS):
                    weights[index, f, t, m] = model["weights"][member]
                    trees = model["members"][member].estimators_
                    if len(trees) != n_trees:
                        raise ValueError(f"Unexpected number of trees in split {split}")
                    for tr, estimator in enumerate(trees):
                        tree = estimator.tree_
                        if tree.node_count > np.iinfo(np.int16).max:
                            raise ValueError("Packed tree indices exceed int16")
                        roots[index, f, t, m, tr] = root
                        root += tree.node_count
                        for field, attr in TREE_FIELDS.items():
                            values = np.asarray(getattr(tree, attr), dtype=ARRAY_DTYPES[field]).ravel()
                            if field == "feature":
                                values = values.copy()
                                used = values >= 0
                                values[used] = local[values[used]]
                            part[field].append(values)
        for field in TREE_FIELDS:
            nodes[field].append(np.concatenate(part[field]))
        if (index + 1) % 10 == 0 or index + 1 == len(models):
            print(f"Packed {index + 1}/{len(models)} spatial model bundles", flush=True)
    if not np.allclose(weights.sum(axis=-1), 1., atol=1e-12):
        raise ValueError("Packed ensemble weights do not sum to one")

    directory.mkdir(parents=True, exist_ok=True)
    for field, data in nodes.items():
        np.save(directory / field, np.concatenate(data))
    for field, data in [("roots", roots), ("weights", weights), ("folds", folds)]:
        np.save(directory / field, data)
    params = [list(key) for key in inputs]
    meta = {**{trait: {"features": [key[0] for key in params]} for trait in TRAITS},
            "schema": SCHEMA, "splits": list(models), "panels": panels,
            "model_sha256": source, "scaling": params, "trees_per_member": n_trees}
    _write_json_atomic(packed, meta)
    return meta


def standardized_points(support, scaling, order="F"):
    """Produce the identical float32 model input, imputing invalid cells at the fitted mean."""
    columns = defaultdict(list)
    for index, (name, mean, scale) in enumerate(scaling):
        columns[name].append((index, mean, scale))
    x = np.empty((support.point_count, len(scaling)), dtype=np.float32, order=order)
    for name, positions in columns.items():
        raw = build_point_predictors(support, [name])[:, 0]
        finite = np.isfinite(raw)
        for index, mean, scale in positions:
            standardized = (np.where(finite, raw, mean) - mean) / scale
            x[:, index] = standardized
    x.flags.writeable = False
    return x


class SharedCPUForest(ForestCache):
    def predict_points(self, points, batch_index, annual_id):
        return self.predict((points,) * len(TRAITS), batch_index, annual_id)


class SharedOpenCLForest(OpenCLForest):
    """Reuse the original kernel while uploading common feature columns once."""

    def _upload_points(self, matrices, n):
        points = matrices[0]
        if self.matrices is points:
            return
        self._release_points()
        self.point_buffers.append(self._buffer(points.ravel(order="F")))
        self.point_buffers.append(self._buffer(np.zeros(len(TRAITS), dtype=np.int32)))
        self.point_buffers.append(self._buffer(size=n * len(TRAITS) * np.dtype(np.float64).itemsize))
        self.matrices = points

    def predict_points(self, points, batch_index, annual_id):
        return self.predict((points,) * len(TRAITS), batch_index, annual_id)
