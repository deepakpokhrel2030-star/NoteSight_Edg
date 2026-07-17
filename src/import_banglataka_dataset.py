"""Import the public BanglaTaka/Mendeley image dataset into NoteSight Edg splits."""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DENOMINATIONS = ("2", "5", "10", "20", "50", "100", "200", "500", "1000")
SPLITS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def split_for_index(index: int, total: int) -> str:
    train_end = round(total * SPLITS["train"])
    validation_end = train_end + round(total * SPLITS["validation"])
    if index < train_end:
        return "train"
    if index < validation_end:
        return "validation"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        default="public_datasets/banglataka/Bangladeshi_Paper_Currency_Raw",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--holdout-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    data_dir = Path(args.data_dir)
    if not source_dir.exists():
        raise SystemExit(f"Source directory not found: {source_dir}")

    for split in ("raw", "train", "validation", "test", "pi_holdout"):
        reset_dir(data_dir / split)

    labels = [f"BDT_{denomination}" for denomination in DENOMINATIONS]
    Path("pi_app/labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (data_dir / "class_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")

    rows: list[dict[str, str]] = []
    randomizer = random.Random(args.seed)
    for denomination in DENOMINATIONS:
        label = f"BDT_{denomination}"
        images = sorted(
            path
            for path in (source_dir / denomination).iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES
        )
        randomizer.shuffle(images)
        holdout = images[: args.holdout_per_class]
        remaining = images[args.holdout_per_class :]

        for image in holdout:
            filename = f"{label}_{image.name.replace(' ', '_')}"
            destination = data_dir / "pi_holdout" / label / filename
            link_or_copy(image, destination)
            rows.append(
                {
                    "filename": filename,
                    "class": label,
                    "currency": "BDT",
                    "denomination": denomination,
                    "note_id": "public_unknown",
                    "side": "unknown",
                    "lighting": "public_dataset",
                    "angle": "public_dataset",
                    "distance": "public_dataset",
                    "background": "background_removed",
                    "camera": "public_mobile_cameras",
                    "session": "banglataka_mendeley_v1",
                    "dataset_split": "pi_holdout",
                }
            )

        for index, image in enumerate(remaining):
            split = split_for_index(index, len(remaining))
            filename = f"{label}_{image.name.replace(' ', '_')}"
            destination = data_dir / split / label / filename
            link_or_copy(image, destination)
            rows.append(
                {
                    "filename": filename,
                    "class": label,
                    "currency": "BDT",
                    "denomination": denomination,
                    "note_id": "public_unknown",
                    "side": "unknown",
                    "lighting": "public_dataset",
                    "angle": "public_dataset",
                    "distance": "public_dataset",
                    "background": "background_removed",
                    "camera": "public_mobile_cameras",
                    "session": "banglataka_mendeley_v1",
                    "dataset_split": split,
                }
            )

    with (data_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (data_dir / "dataset_readme.txt").write_text(
        "Dataset purpose:\n"
        "Bangladeshi Taka banknote denomination recognition.\n\n"
        "Source:\n"
        "A Diverse Image Dataset for Bangladeshi Currency Recognition, Mendeley Data, V1, DOI 10.17632/3cv2sypkkh.1.\n\n"
        "License:\n"
        "CC BY 4.0. Cite Md Naimul Islam Nuhash, Sadia Akter, and Mayen Uddin Mojumdar.\n\n"
        "Classes:\n"
        "BDT 2, 5, 10, 20, 50, 100, 200, 500, 1000.\n\n"
        "Limitation:\n"
        "This is an online public dataset, not locally captured Raspberry Pi evidence. It supports denomination recognition only, not authentication or counterfeit detection.\n",
        encoding="utf-8",
    )
    print(f"Imported {len(rows)} images into {data_dir}")


if __name__ == "__main__":
    main()
