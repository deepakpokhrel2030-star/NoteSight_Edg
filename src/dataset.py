"""Shared dataset helpers for NoteSight Edg training scripts."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE


def load_image_dataset(
    directory: str | Path,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    shuffle: bool = True,
) -> tf.data.Dataset:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")

    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def validation_dir(data_dir: str | Path) -> Path:
    root = Path(data_dir)
    preferred = root / "validation"
    fallback = root / "val"
    if preferred.exists():
        return preferred
    return fallback


def prepare(ds: tf.data.Dataset, training: bool = False) -> tf.data.Dataset:
    if training:
        ds = ds.shuffle(1000)
    return ds.prefetch(AUTOTUNE)


def save_labels(class_names: list[str], output_path: str | Path) -> None:
    Path(output_path).write_text("\n".join(class_names) + "\n", encoding="utf-8")


def class_count(dataset_dir: str | Path) -> dict[str, int]:
    root = Path(dataset_dir)
    counts: dict[str, int] = {}
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        counts[class_dir.name] = sum(
            1
            for image_path in class_dir.rglob("*")
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
    return counts
