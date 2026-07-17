"""Check whether the NoteSight Edg dataset is ready for training."""

from __future__ import annotations

from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED_SPLITS = ("train", "validation", "test")


def count_images(class_dir: Path) -> int:
    return sum(1 for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def main() -> None:
    data_dir = Path("data")
    labels_path = Path("pi_app/labels.txt")
    labels = [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    ready = True
    for split in REQUIRED_SPLITS:
        split_dir = data_dir / split
        if split == "validation" and not split_dir.exists():
            split_dir = data_dir / "val"
        print(f"\n{split_dir.relative_to(data_dir)}")
        for label in labels:
            class_dir = split_dir / label
            count = count_images(class_dir)
            print(f"  {label}: {count}")
            if count == 0:
                ready = False

    if ready:
        print("\nDataset has at least one image per class in train, val, and test.")
    else:
        print("\nDataset is not ready: add images to every class folder before training.")


if __name__ == "__main__":
    main()
