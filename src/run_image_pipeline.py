"""Run the full NoteSight Edg image-model training pipeline.

This script deliberately refuses to run if the local RGB image dataset is empty.
It trains the baseline CNN, trains MobileNetV3-Small, evaluates both models,
and converts the selected MobileNetV3 model to Float32 and INT8 TFLite.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED_SPLITS = ("train", "validation", "test")


def labels() -> list[str]:
    return [
        line.strip()
        for line in Path("pi_app/labels.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def count_images(path: Path) -> int:
    return sum(1 for image_path in path.rglob("*") if image_path.suffix.lower() in IMAGE_SUFFIXES)


def assert_dataset_ready(data_dir: Path) -> None:
    missing: list[str] = []
    for split in REQUIRED_SPLITS:
        for label in labels():
            class_dir = data_dir / split / label
            if count_images(class_dir) == 0:
                missing.append(str(class_dir))
    if missing:
        print("Cannot train the RGB image model yet. These folders have no images:")
        for path in missing:
            print(f"  {path}")
        raise SystemExit(2)


def run(command: list[str]) -> None:
    print("\n$", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--baseline-epochs", type=int, default=30)
    parser.add_argument("--mobilenet-epochs", type=int, default=30)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    assert_dataset_ready(data_dir)

    py = sys.executable
    run(
        [
            py,
            "src/train_baseline.py",
            "--data-dir",
            str(data_dir),
            "--epochs",
            str(args.baseline_epochs),
            "--batch-size",
            str(args.batch_size),
        ]
    )
    run(
        [
            py,
            "src/train_mobilenet.py",
            "--data-dir",
            str(data_dir),
            "--epochs",
            str(args.mobilenet_epochs),
            "--fine-tune-epochs",
            str(args.fine_tune_epochs),
            "--batch-size",
            str(args.batch_size),
        ]
    )
    run([py, "src/evaluate.py", "--model", "models/baseline_cnn.keras", "--data-dir", str(data_dir / "test")])
    run([py, "src/evaluate.py", "--model", "models/mobilenetv3.keras", "--data-dir", str(data_dir / "test")])
    run([py, "src/convert_tflite.py", "--model", "models/mobilenetv3.keras", "--data-dir", str(data_dir / "train")])

    print("\nImage pipeline complete. Copy models/model_int8.tflite and models/labels.txt to pi_app/.")


if __name__ == "__main__":
    main()
