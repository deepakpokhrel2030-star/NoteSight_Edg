"""Split raw NoteSight Edg images into train/validation/test/pi_holdout folders.

The split is group-aware: images with the same note_id and session stay in the
same split to reduce leakage from near-duplicate captures.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_RATIOS = (("train", 0.70), ("validation", 0.15), ("test", 0.15))


def metadata_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split_groups(groups: list[tuple[str, str]], seed: int) -> dict[tuple[str, str], str]:
    shuffled = groups[:]
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    train_end = max(1, round(total * SPLIT_RATIOS[0][1]))
    validation_end = max(train_end + 1, round(total * (SPLIT_RATIOS[0][1] + SPLIT_RATIOS[1][1])))
    assignment: dict[tuple[str, str], str] = {}
    for index, group in enumerate(shuffled):
        if index < train_end:
            assignment[group] = "train"
        elif index < validation_end:
            assignment[group] = "validation"
        else:
            assignment[group] = "test"
    return assignment


def copy_image(raw_dir: Path, output_root: Path, row: dict[str, str], split: str) -> None:
    label = row["class"]
    filename = row["filename"]
    source = raw_dir / label / filename
    if not source.exists():
        candidates = list((raw_dir / label).glob(filename))
        if candidates:
            source = candidates[0]
    if not source.exists() or source.suffix.lower() not in IMAGE_SUFFIXES:
        raise FileNotFoundError(f"Raw image not found: {source}")

    destination = output_root / split / label / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    metadata_path = data_dir / "metadata.csv"
    rows = metadata_rows(metadata_path)
    if not rows:
        raise SystemExit("metadata.csv has no image rows yet.")

    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_by_class: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        label = row["class"]
        group = (row.get("note_id", ""), row.get("session", ""))
        if group not in seen_by_class[label]:
            by_class[label].append(group)
            seen_by_class[label].add(group)

    assignments: dict[str, dict[tuple[str, str], str]] = {}
    for label, groups in by_class.items():
        if len(groups) < 3:
            print(f"Warning: {label} has fewer than 3 note/session groups; leakage risk is higher.")
        assignments[label] = split_groups(groups, args.seed)

    updated_rows = []
    for row in rows:
        label = row["class"]
        requested_split = row.get("dataset_split", "").strip()
        if requested_split == "pi_holdout":
            split = "pi_holdout"
        elif requested_split in {"train", "validation", "test"}:
            split = requested_split
        else:
            group = (row.get("note_id", ""), row.get("session", ""))
            split = assignments[label][group]
        copy_image(raw_dir, data_dir, row, split)
        row["dataset_split"] = split
        updated_rows.append(row)

    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=updated_rows[0].keys())
        writer.writeheader()
        writer.writerows(updated_rows)
    print("Copied raw images into split folders and updated metadata.csv.")


if __name__ == "__main__":
    main()
