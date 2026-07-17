"""Train a baseline CNN for NoteSight Edg."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path("results") / ".matplotlib").resolve()))

import matplotlib.pyplot as plt
import tensorflow as tf

from dataset import class_count, load_image_dataset, prepare, save_labels, validation_dir


def build_baseline(num_classes: int, image_size: tuple[int, int]) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="notesight_edg_baseline_cnn")


def plot_history(history: tf.keras.callbacks.History, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    image_size = (224, 224)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_ds = load_image_dataset(Path(args.data_dir) / "train", image_size, args.batch_size)
    val_path = validation_dir(args.data_dir)
    val_ds = load_image_dataset(val_path, image_size, args.batch_size, shuffle=False)
    class_names = train_ds.class_names
    save_labels(class_names, models_dir / "labels.txt")

    model = build_baseline(len(class_names), image_size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint(models_dir / "baseline_cnn.keras", save_best_only=True),
    ]
    history = model.fit(
        prepare(train_ds, training=True),
        validation_data=prepare(val_ds),
        epochs=args.epochs,
        callbacks=callbacks,
    )

    model.save(models_dir / "baseline_cnn_final.keras")
    plot_history(history, results_dir / "baseline_training_curves.png")
    (results_dir / "baseline_history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    (results_dir / "class_counts.json").write_text(
        json.dumps(
            {
                "train": class_count(Path(args.data_dir) / "train"),
                "validation": class_count(val_path),
                "test": class_count(Path(args.data_dir) / "test"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
