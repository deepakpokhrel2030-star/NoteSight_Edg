"""Train MobileNetV3-Small for NoteSight Edg."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path("results") / ".matplotlib").resolve()))

import matplotlib.pyplot as plt
import tensorflow as tf

from dataset import load_image_dataset, prepare, save_labels, validation_dir


def build_mobilenet(num_classes: int, image_size: tuple[int, int]) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)
    x = tf.keras.applications.mobilenet_v3.preprocess_input(x)
    base = tf.keras.applications.MobileNetV3Small(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size[0], image_size[1], 3),
    )
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="notesight_edg_mobilenetv3_small")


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
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    image_size = (224, 224)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_ds = load_image_dataset(Path(args.data_dir) / "train", image_size, args.batch_size)
    val_ds = load_image_dataset(validation_dir(args.data_dir), image_size, args.batch_size, shuffle=False)
    class_names = train_ds.class_names
    save_labels(class_names, models_dir / "labels.txt")

    model = build_mobilenet(len(class_names), image_size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint(models_dir / "mobilenetv3.keras", save_best_only=True),
    ]
    history = model.fit(
        prepare(train_ds, training=True),
        validation_data=prepare(val_ds),
        epochs=args.epochs,
        callbacks=callbacks,
    )

    base_model = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    base_model.trainable = True
    for layer in base_model.layers[:-25]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    fine_history = model.fit(
        prepare(train_ds, training=True),
        validation_data=prepare(val_ds),
        epochs=args.fine_tune_epochs,
        callbacks=callbacks,
    )

    model.save(models_dir / "mobilenetv3_final.keras")
    merged_history = {
        key: history.history.get(key, []) + fine_history.history.get(key, [])
        for key in set(history.history) | set(fine_history.history)
    }
    plot_history(type("HistoryLike", (), {"history": merged_history})(), results_dir / "mobilenetv3_training_curves.png")
    (results_dir / "mobilenetv3_history.json").write_text(json.dumps(merged_history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
