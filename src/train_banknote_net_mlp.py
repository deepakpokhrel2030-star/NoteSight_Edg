"""Train a compact neural-network classifier from BankNote-Net embeddings."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path("results") / ".matplotlib").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".feather":
        return pd.read_feather(path)
    return pd.read_csv(path)


def prepare_data(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, LabelEncoder, list[str]]:
    if {"Currency", "Denomination"}.issubset(frame.columns):
        labels = frame["Currency"].astype(str) + "_" + frame["Denomination"].astype(str)
    else:
        raise ValueError("Expected BankNote-Net columns Currency and Denomination.")

    feature_columns = [column for column in frame.columns if column.startswith("v_")]
    features = frame[feature_columns].astype("float32").to_numpy()
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    return features, encoded_labels, encoder, feature_columns


def build_model(input_dim: int, num_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(input_dim,)),
            tf.keras.layers.Normalization(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="banknote_net_embedding_mlp",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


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
    parser.add_argument("--input", default="public_datasets/banknote-net/data/banknote_net.feather")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    features, labels, encoder, feature_columns = prepare_data(load_table(input_path))
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )
    train_x, val_x, train_y, val_y = train_test_split(
        train_x,
        train_y,
        test_size=0.15,
        random_state=args.seed,
        stratify=train_y,
    )

    model = build_model(train_x.shape[1], len(encoder.classes_))
    normalization = model.layers[0]
    normalization.adapt(train_x)
    history = model.fit(
        train_x,
        train_y,
        validation_data=(val_x, val_y),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        verbose=2,
    )

    probabilities = model.predict(test_x, batch_size=args.batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    report = classification_report(
        test_y,
        predictions,
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    model.save(models_dir / "banknote_net_embedding_mlp.keras")
    (models_dir / "banknote_net_embedding_mlp_labels.txt").write_text(
        "\n".join(encoder.classes_) + "\n",
        encoding="utf-8",
    )
    (models_dir / "banknote_net_embedding_features.json").write_text(
        json.dumps(feature_columns, indent=2),
        encoding="utf-8",
    )
    (results_dir / "banknote_net_embedding_mlp_report.json").write_text(
        json.dumps(
            {
                "source": str(input_path),
                "feature_count": len(feature_columns),
                "classes": len(encoder.classes_),
                "report": report,
                "note": "Compact neural-network classifier trained from BankNote-Net embeddings.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_history(history, results_dir / "banknote_net_embedding_mlp_curves.png")
    print(json.dumps(report["macro avg"], indent=2))


if __name__ == "__main__":
    main()
