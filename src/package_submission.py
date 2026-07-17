"""Create coursework Code and Dataset ZIP files."""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path


CODE_INCLUDE = (
    "src",
    "pi_app",
    "models",
    "results",
    "README.md",
    "requirements.txt",
)
DATASET_INCLUDE = (
    "data/train",
    "data/validation",
    "data/test",
    "data/pi_holdout",
    "data/metadata.csv",
    "data/class_labels.txt",
    "data/dataset_readme.txt",
)
EXCLUDE_PARTS = {"__pycache__", ".DS_Store", ".matplotlib"}


def should_include(path: Path) -> bool:
    return not any(part in EXCLUDE_PARTS for part in path.parts)


def add_path(zip_file: zipfile.ZipFile, path: Path, arc_prefix: Path = Path()) -> None:
    if path.is_file() and should_include(path):
        zip_file.write(path, arc_prefix / path)
        return
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and should_include(child):
                zip_file.write(child, arc_prefix / child)


def make_zip(output_path: Path, includes: tuple[str, ...]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for item in includes:
            path = Path(item)
            if path.exists():
                add_path(zip_file, path)
            else:
                print(f"Warning: missing {path}")
    print(f"Created {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="PokhrelDeepakB00916368")
    parser.add_argument("--output-dir", default="submission")
    parser.add_argument(
        "--allow-noncompliant-dataset",
        action="store_true",
        help="Create ZIPs even when the PDF dataset compliance check fails.",
    )
    args = parser.parse_args()

    if not args.allow_noncompliant_dataset:
        result = subprocess.run(
            [sys.executable, "src/check_pdf_compliance.py", "--data-dir", "data"],
        )
        if result.returncode != 0:
            raise SystemExit(result.returncode)

    output_dir = Path(args.output_dir)
    make_zip(output_dir / f"{args.prefix}_Code.zip", CODE_INCLUDE)
    make_zip(output_dir / f"{args.prefix}_Dataset.zip", DATASET_INCLUDE)


if __name__ == "__main__":
    main()
