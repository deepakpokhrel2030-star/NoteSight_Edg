"""Check whether the NoteSight Edg dataset is ready for the CW2 PDF requirements."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path


REQUIRED_LABELS = [
    "GBP_5",
    "GBP_10",
    "GBP_20",
    "GBP_50",
    "EUR_5",
    "EUR_10",
    "EUR_20",
    "USD_1",
    "USD_5",
    "USD_10",
]
REQUIRED_COLUMNS = [
    "filename",
    "class",
    "currency",
    "denomination",
    "note_id",
    "side",
    "lighting",
    "angle",
    "distance",
    "background",
    "camera",
    "session",
    "dataset_split",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_COUNTS = {"train": 70, "validation": 15, "test": 15, "pi_holdout": 20}
ONLINE_SOURCE_MARKERS = {
    "online",
    "kaggle",
    "wikimedia",
    "specimen",
    "generated",
    "synthetic",
    "official image",
    "bank of england",
    "u.s. currency",
}


def image_count(root: Path, split: str, label: str) -> int:
    folder = root / split / label
    if not folder.exists():
        return 0
    return sum(1 for path in folder.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def read_labels(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_metadata(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return [], []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def source_looks_online(row: dict[str, str]) -> bool:
    text = " ".join(
        row.get(column, "")
        for column in ("camera", "session", "source_url", "background", "filename")
    ).lower()
    return any(marker in text for marker in ONLINE_SOURCE_MARKERS)


def check(data_dir: Path, strict_counts: bool) -> list[str]:
    failures: list[str] = []
    labels = read_labels(data_dir / "class_labels.txt")
    if labels != REQUIRED_LABELS:
        failures.append(
            "class_labels.txt must contain exactly: " + ", ".join(REQUIRED_LABELS)
        )

    for split, minimum in TARGET_COUNTS.items():
        for label in REQUIRED_LABELS:
            count = image_count(data_dir, split, label)
            if count < minimum:
                failures.append(f"{split}/{label} has {count} images; expected at least {minimum}")
            if strict_counts and count != minimum:
                failures.append(f"{split}/{label} has {count} images; expected exactly {minimum}")

    columns, rows = read_metadata(data_dir / "metadata.csv")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing_columns:
        failures.append("metadata.csv is missing columns: " + ", ".join(missing_columns))
    if not rows:
        failures.append("metadata.csv has no image rows")

    split_label_rows: Counter[tuple[str, str]] = Counter()
    online_rows = 0
    bad_labels = set()
    missing_values: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        label = row.get("class", "")
        split = row.get("dataset_split", "")
        if label not in REQUIRED_LABELS:
            bad_labels.add(label)
        if split in TARGET_COUNTS and label in REQUIRED_LABELS:
            split_label_rows[(split, label)] += 1
        if source_looks_online(row):
            online_rows += 1
        for column in REQUIRED_COLUMNS:
            if not row.get(column, "").strip():
                missing_values[column] += 1

    if bad_labels:
        failures.append("metadata.csv contains unexpected class labels: " + ", ".join(sorted(bad_labels)))
    for split, minimum in TARGET_COUNTS.items():
        for label in REQUIRED_LABELS:
            row_count = split_label_rows[(split, label)]
            if row_count < minimum:
                failures.append(f"metadata.csv has {row_count} rows for {split}/{label}; expected at least {minimum}")
    if missing_values:
        detail = ", ".join(f"{column}={count}" for column, count in sorted(missing_values.items()))
        failures.append("metadata.csv has blank required values: " + detail)
    if online_rows:
        failures.append(
            f"metadata.csv still describes {online_rows} online/generated rows; PDF-compliant final data should be locally captured photos"
        )

    readme = (data_dir / "dataset_readme.txt").read_text(encoding="utf-8").lower() if (data_dir / "dataset_readme.txt").exists() else ""
    if "online" in readme or "generated" in readme or "synthetic" in readme:
        failures.append("dataset_readme.txt still declares online/generated data")
    if "authenticate" in readme and "do not" not in readme:
        failures.append("dataset_readme.txt must not imply banknote authentication")

    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--strict-counts", action="store_true")
    args = parser.parse_args()

    failures = check(Path(args.data_dir), args.strict_counts)
    if failures:
        print("PDF compliance check: FAIL")
        for failure in failures:
            print(f"- {failure}")
        sys.exit(1)
    print("PDF compliance check: PASS")


if __name__ == "__main__":
    main()
