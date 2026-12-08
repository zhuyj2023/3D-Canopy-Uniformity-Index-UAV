"""Rebuild the full fused-point input cache for the unified yield analysis."""

import argparse
from pathlib import Path

import pandas as pd

from point_support import prepare_point_support
from unified_native_spatial import RAW_SUPPORT, ROOT, XYZ, read_support_manifest


DEFAULT = RAW_SUPPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("Expected a positive worker count")
    data = ROOT / "data"
    if not options.verify_only:
        prepare_point_support(data, options.cache, spacing=0., workers=options.workers)
    entries = read_support_manifest(options.cache, pd.read_csv(XYZ))
    archived = pd.read_csv(data / "原始融合点云清单.csv").set_index("path")
    if set(archived.index) != {row["source_file"] for row in entries.values()}:
        raise ValueError("The native point cache and original point inventory disagree")
    for row in entries.values():
        original = archived.loc[row["source_file"]]
        if row["rows_raw"] != original.rows or row["source_sha256_manifest"] != original.sha256:
            raise ValueError(f"Unexpected raw point provenance for annual ID {row['annual_id']}")
    print(f"Verified {len(entries)} full plot-stage supports and {sum(row['rows_raw'] for row in entries.values()):,} points",
          flush=True)


if __name__ == "__main__":
    main()
