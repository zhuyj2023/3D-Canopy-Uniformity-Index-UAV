"""Reproduce the figures, tables, and reported checks of the 2026-12-07 manuscript."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PLOTS = {
    "Fig3_field_measured_distributions": (3300, 2100),
    "Fig4_2022_VI_TI_VITI_AL_training_selection": (3600, 2550),
    "Fig5_2022_VITI_AL_training_selection": (3600, 2550),
    "Fig6_2022_stage_dependent_3dui": (3900, 2550),
    "Fig7_2022_yield_prediction_short_labels": (3900, 1650),
}
ILLUSTRATIONS = {
    "Fig1_study_area_and_sampling.png": (4023, 2369),
    "Fig2_LiDAR_multispectral_workflow.png": (6010, 3631),
}


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def verify_raw_data() -> None:
    entries = (DATA / "input_manifest.sha256").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        digest, name = entry.split("  ", maxsplit=1)
        verify_digest(DATA / name, digest)
    with (DATA / "原始融合点云清单.csv").open(encoding="utf-8-sig", newline="") as stream:
        fused = list(csv.DictReader(stream))
    if len(fused) != 168 or len({row["path"] for row in fused}) != 168:
        raise ValueError("Expected a manifest of 168 distinct fused point tables.")
    for row in fused:
        path = DATA / row["path"]
        if path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Size mismatch: {path.relative_to(ROOT)}")
        verify_digest(path, row["sha256"])
    print(f"Verified {len(entries)} reference inputs and {len(fused)} fused point tables.", flush=True)


def run_script(name: str, *args: str) -> None:
    print(f"Running {name}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "code" / name), *args],
                   cwd=ROOT, check=True)


def verify_plots(verify_manuscript: bool) -> None:
    from xml.etree import ElementTree

    from PIL import Image

    for name, expected_size in ILLUSTRATIONS.items():
        with Image.open(ROOT / "figures" / name) as png:
            if png.size != expected_size:
                raise ValueError(f"Unexpected archived canvas size: {name}")
            png.verify()
    for stem, expected_size in PLOTS.items():
        base = ROOT / "figures" / stem
        with Image.open(base.with_suffix(".png")) as png:
            dpi = png.info.get("dpi", (0, 0))
            if png.size != expected_size or any(abs(axis_dpi - 300) > 0.1 for axis_dpi in dpi):
                raise ValueError(f"Unexpected canvas size or resolution: {stem}")
            png.verify()
        if ElementTree.parse(base.with_suffix(".svg")).getroot().tag != "{http://www.w3.org/2000/svg}svg":
            raise ValueError(f"Invalid SVG root: {stem}")
    if verify_manuscript:
        entries = (DATA / "manuscript" / "figures.sha256").read_text(encoding="utf-8-sig").splitlines()
        expected = {f"{stem}.png" for stem in PLOTS} | set(ILLUSTRATIONS)
        digests = {name: digest for digest, name in (entry.split("  ", maxsplit=1) for entry in entries)}
        if len(entries) != len(expected) or set(digests) != expected:
            raise ValueError("The manuscript image manifest must list Figures 1–7 once each.")
        for name, digest in digests.items():
            verify_digest(ROOT / "figures" / name, digest)
        print("Verified seven PNG files byte-for-byte against the final Word manuscript.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-yield", action="store_true",
                        help="Refit all seven yield configurations from processed plot-stage data.")
    parser.add_argument("--fit-c4", action="store_true",
                        help="Refit the final S2 reference and all three texture sensitivity settings.")
    parser.add_argument("--rebuild-associations", action="store_true", help="Recompute the Figure 6 source tables.")
    parser.add_argument("--verify-raw", action="store_true", help="Check the SHA-256 of every raw input.")
    parser.add_argument("--verify-manuscript", action="store_true",
                        help="Check PNG hashes against the seven figures embedded in the final manuscript.")
    parser.add_argument("--workers", type=int, default=4, help="Workers for model refits.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.verify_raw:
        verify_raw_data()
    if args.rebuild_associations:
        run_script("build_fig6_unified_stage_associations.py")
        run_script("build_fig6_selected_3dui.py")
        run_script("build_fig6_full_season.py")
        run_script("build_fig6_season_and_stages.py")
    run_script("plot_fig3_field_measured_distributions.py")
    run_script("plot_fig4_fig5_al_training_selection.py")
    run_script("plot_fig6_stage_dependent_3dui.py")
    refit_args = ("--refit", "--workers", str(args.workers)) if args.fit_yield else ()
    run_script("yield_reproduction/reproduce_yield.py", *refit_args)
    run_script("build_manuscript_tables.py", "--output", str(RESULTS / "05_manuscript_tables"))
    run_script("rebuild_manuscript_support.py", "--output", str(RESULTS / "06_manuscript_support"))
    c4_results = RESULTS / "07_c4_parameter_sensitivity"
    c4_data = DATA / "c4_parameter_sensitivity"
    if args.fit_c4:
        c4_args = ("--workers", str(args.workers),
                   "--texture", f"gray64={c4_data / 'gray64_raw.csv.gz'}",
                   "--texture", f"voxel26mm={c4_data / 'voxel26mm_raw.csv.gz'}")
    else:
        c4_args = ("--predictions-only", str(c4_results / "heldout_stage_predictions.csv.gz"))
    run_script("yield_reproduction/run_c4_parameter_sensitivity.py",
               "--output", str(c4_results), "--require-full", *c4_args)
    verify_plots(args.verify_manuscript)
    print("Checked the two archived illustrations and five 300 dpi analysis figures with SVGs.")


if __name__ == "__main__":
    main()
