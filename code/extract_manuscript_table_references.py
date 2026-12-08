"""Extract the eight labelled table references from the revised maize manuscript."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from build_manuscript_tables import HERE, REFERENCES, TABLE_NAMES, write_csv


M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
TABLE_CAPTIONS = (
    (
        "Technical specifications of MicaSense Altum multispectral camera.",
        "The technical specifications and collection dates of the MicaSense Altum multispectral camera.",
        "Technical specifications of the MicaSense Altum multispectral camera and dates of UAV acquisitions and field sampling.",
    ),
    ("Vegetation indices and texture indices used for model development.",),
    ("Definitions of height-layer and whole-point-cloud statistics.",),
    (
        "Base three-dimensional texture metrics and fixed 3DUI formulas",
        "Standardized three-dimensional texture metrics and fixed 3DUI formulas",
    ),
    ("Best individual active-learning strategy and full-feature EAL for the VI+TI predictor set.",),
    ("Stage-specific VI+TI prediction performance in 2022 across 100 outer holdouts.",),
    ("Actual VI+TI subset sizes for EAL+FS and mean outer-holdout R2",),
    ("Whole-season maize yield prediction under 100 plot-level holdouts in 2022.",),
)


def math_text(node):
    tag = node.tag.removeprefix(M)
    if tag == "ctrlPr":
        return ""

    def argument(role):
        return math_text(node.find(M + role))

    if tag == "r":
        return "".join(child.text or "" for child in node.findall(M + "t"))
    if tag == "sSub":
        return argument("e") + "_{" + argument("sub") + "}"
    if tag == "sSup":
        return "{" + argument("e") + "}^{" + argument("sup") + "}"
    if tag == "f":
        return r"\frac{" + argument("num") + "}{" + argument("den") + "}"
    if tag == "rad":
        if argument("deg"):
            raise ValueError("The eight tables are expected to use square roots only")
        return r"\sqrt{" + argument("e") + "}"
    if tag == "d":
        props = node.find(M + "dPr")

        def delim(name, default):
            value = props.find(M + name)
            return value.get(M + "val") if value is not None else default

        return delim("begChr", "(") + argument("e") + delim("endChr", ")")
    if tag in {"oMath", "oMathPara", "e", "sub", "sup", "num", "den", "deg"}:
        return "".join(math_text(child) for child in node)
    raise ValueError(f"Unexpected Word math element {tag}")


def paragraph_text(node):
    if node.tag in {M + "oMath", M + "oMathPara"}:
        return math_text(node).replace("×", r"\times ").replace("−", "-")
    if node.tag in {W + "t", W + "delText"}:
        return node.text or ""
    if node.tag == W + "br":
        return "\n"
    return "".join(paragraph_text(child) for child in node)


def labelled_tables(path):
    with ZipFile(path) as zip_file:
        body = ET.fromstring(zip_file.read("word/document.xml")).find(W + "body")
    found = {}
    next_table = None
    for item in body:
        if item.tag == W + "p":
            text = "".join(run.text or "" for run in item.iter(W + "t"))
            for number, captions in enumerate(TABLE_CAPTIONS, start=1):
                if text.startswith(tuple(f"Table {number}. {caption}" for caption in captions)):
                    next_table = number
                    break
        if item.tag == W + "tbl" and next_table:
            found[next_table] = item
            next_table = None
    if set(found) != set(range(1, 9)):
        raise ValueError(f"Could not locate all eight manuscript tables by caption. Found {sorted(found)}")
    return found


def cell_text(cell, table_number, is_header):
    value = "\n".join(paragraph_text(para) for para in cell.findall(W + "p")).strip()
    if is_header:
        value = value.replace("R2", "R²")
    if table_number == 5:
        value = value.replace("cm2", "cm²")
    if table_number in {2, 4}:
        value = " ".join(value.split())
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / REFERENCES)
    args = parser.parse_args()
    tables = labelled_tables(args.manuscript)
    args.output.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(TABLE_NAMES, start=1):
        rows = [
            [cell_text(cell, number, index == 0) for cell in row.findall(W + "tc")]
            for index, row in enumerate(tables[number].findall(W + "tr"))
        ]
        write_csv(args.output / name, rows)
    print(f"Extracted the eight reference tables to {args.output}")


if __name__ == "__main__":
    main()
