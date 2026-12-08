"""Trait definitions and plot partitions for the fixed-feature analysis."""

from pathlib import Path

import pandas as pd


STAGES = ("V6", "V12", "R2")
TRAITS = ("AGB", "PNC", "LCC", "CGI3")
LAYERS = (10, 30, 50, 70, 90)
FORMULAS = {
    "ENT_CON": {"ENT": -.5, "CON": -.5},
    "ASM_CON": {"ASM": .5, "CON": -.5},
    "ASM_HOM": {"ASM": .5, "HOM": .5},
    "ENT_HOM": {"ENT": -.5, "HOM": .5},
}
BASIC_TEXTURE = [f"3D__{trait}_{metric}" for trait in TRAITS for metric in ("ASM", "CON", "ENT", "HOM")]
KEYS = ["Plot_ID", "S"]
METADATA = ["ID", "N", "V", "yield"]


def load_split_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, dtype={"Plot_ID": str})
    if set(manifest["split"]) != set(range(1, 101)) or manifest.duplicated(["split", "Plot_ID"]).any():
        raise ValueError("Expected 100 splits with unique plot assignments per split.")
    if manifest.Plot_ID.nunique() != 56:
        raise ValueError("The split manifest should contain 56 physical plots.")
    for split, block in manifest.groupby("split"):
        if block.partition.value_counts().to_dict() != {"train": 39, "test": 17}:
            raise ValueError(f"Unexpected train/test assignment counts for split {split}.")
    return manifest
