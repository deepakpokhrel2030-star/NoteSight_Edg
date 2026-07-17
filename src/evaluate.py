"""Evaluate a NoteSight Edg Keras model and export coursework evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path("results") / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from dataset import load_image_dataset, prepare


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0)
        true_labels.extend(np.argmax(labels.numpy(), axis=1).tolist())
        predicted_labels.extend(np.argmax(probabilities, axis=1).tolist())
    return np.array(true_labels), np.array(predicted_labels)


def plot_confusion_matrix(matrix: np.ndarray, labels: list[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.colorbar(im, ax=ax)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default="data/test")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_image_dataset(args.data_dir, batch_size=args.batch_size, shuffle=False)
    class_names = dataset.class_names
    model = tf.keras.models.load_model(args.model)

    true_labels, predicted_labels = collect_predictions(model, prepare(dataset))
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predicted_labels)

    model_name = Path(args.model).stem
    (results_dir / f"{model_name}_classification_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    np.savetxt(results_dir / f"{model_name}_confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    if not args.no_plot:
        plot_confusion_matrix(matrix, class_names, results_dir / f"{model_name}_confusion_matrix.png")
    print(json.dumps(report["macro avg"], indent=2))


if __name__ == "__main__":
    main()
