"""Audit image quality and create coursework evidence files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "validation", "test", "pi_holdout")
BLUR_MIN_VARIANCE = 70.0
BRIGHTNESS_MIN = 35.0
BRIGHTNESS_MAX = 230.0
MIN_WIDTH = 224
MIN_HEIGHT = 224


def image_paths(data_dir: Path) -> list[tuple[str, str, Path]]:
    paths: list[tuple[str, str, Path]] = []
    for split in SPLITS:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.suffix.lower() in IMAGE_SUFFIXES:
                    paths.append((split, class_dir.name, image_path))
    return paths


def metrics(path: Path) -> dict[str, object]:
    image = cv2.imread(str(path))
    if image is None:
        return {
            "width": 0,
            "height": 0,
            "brightness": 0.0,
            "blur_variance": 0.0,
            "status": "unreadable",
        }
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    brightness = float(np.mean(gray))
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    problems = []
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        problems.append("low_resolution")
    if brightness < BRIGHTNESS_MIN:
        problems.append("too_dark")
    if brightness > BRIGHTNESS_MAX:
        problems.append("too_bright")
    if blur < BLUR_MIN_VARIANCE:
        problems.append("blurry")
    return {
        "width": width,
        "height": height,
        "brightness": round(brightness, 2),
        "blur_variance": round(blur, 2),
        "status": "ok" if not problems else ";".join(problems),
    }


def make_contact_sheet(paths: list[tuple[str, str, Path]], output_path: Path, per_class: int = 3) -> None:
    selected: list[tuple[str, str, Path]] = []
    counts: Counter[str] = Counter()
    for split, label, path in paths:
        if split != "train":
            continue
        if counts[label] < per_class:
            selected.append((split, label, path))
            counts[label] += 1

    if not selected:
        return

    thumb_w, thumb_h = 180, 140
    label_h = 24
    columns = per_class
    labels = sorted({label for _, label, _ in selected})
    rows = len(labels)
    sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    by_label: defaultdict[str, list[Path]] = defaultdict(list)
    for _, label, path in selected:
        by_label[label].append(path)

    for row_index, label in enumerate(labels):
        for column_index, path in enumerate(by_label[label][:per_class]):
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                x = column_index * thumb_w + (thumb_w - image.width) // 2
                y = row_index * (thumb_h + label_h)
                sheet.paste(image, (x, y))
        draw.text((4, row_index * (thumb_h + label_h) + thumb_h + 4), label, fill="black")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    counts: Counter[tuple[str, str]] = Counter()
    status_counts: Counter[str] = Counter()
    paths = image_paths(data_dir)

    for split, label, path in paths:
        row = {
            "split": split,
            "class": label,
            "path": str(path),
            **metrics(path),
        }
        rows.append(row)
        counts[(split, label)] += 1
        status_counts[str(row["status"])] += 1

    csv_path = results_dir / "dataset_quality_audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["split", "class", "path", "width", "height", "brightness", "blur_variance", "status"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_images": len(rows),
        "counts": {f"{split}/{label}": count for (split, label), count in sorted(counts.items())},
        "quality_status": dict(sorted(status_counts.items())),
        "thresholds": {
            "min_width": MIN_WIDTH,
            "min_height": MIN_HEIGHT,
            "brightness_min": BRIGHTNESS_MIN,
            "brightness_max": BRIGHTNESS_MAX,
            "blur_min_variance": BLUR_MIN_VARIANCE,
        },
    }
    (results_dir / "dataset_quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_contact_sheet(paths, results_dir / "dataset_contact_sheet.jpg")

    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
