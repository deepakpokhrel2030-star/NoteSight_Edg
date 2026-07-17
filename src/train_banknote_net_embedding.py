"""Train a public baseline from BankNote-Net embeddings.

BankNote-Net publicly provides embedding tables and an encoder, not a complete
folder of raw RGB banknote photographs. Use this script only as a baseline
experiment separate from the MobileNetV3 image classifier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".feather":
        return pd.read_feather(path)
    return pd.read_csv(path)


def infer_columns(frame: pd.DataFrame, label_column: str | None) -> tuple[list[str], str]:
    if label_column:
        if label_column not in frame.columns:
            raise ValueError(f"Label column not found: {label_column}")
        label = label_column
    elif {"Currency", "Denomination"}.issubset(frame.columns):
        label = "Currency_Denomination"
        frame[label] = frame["Currency"].astype(str) + "_" + frame["Denomination"].astype(str)
    else:
        candidates = ["class", "label", "Denomination", "denomination", "currency_denomination", "note"]
        label = next((column for column in candidates if column in frame.columns), "")
        if not label:
            raise ValueError(f"Could not infer label column. Columns: {list(frame.columns)}")

    feature_columns = [
        column
        for column in frame.columns
        if column.startswith("v_") and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not feature_columns:
        raise ValueError("No numeric embedding columns found.")
    return feature_columns, label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="public_datasets/banknote-net/data/banknote_net.feather")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"BankNote-Net table not found: {input_path}")

    results_dir = Path(args.results_dir)
    models_dir = Path(args.models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    frame = load_table(input_path)
    feature_columns, label_column = infer_columns(frame, args.label_column)
    frame = frame.dropna(subset=feature_columns + [label_column])

    encoder = LabelEncoder()
    labels = encoder.fit_transform(frame[label_column].astype(str))
    train_x, test_x, train_y, test_y = train_test_split(
        frame[feature_columns],
        labels,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )

    classifier = RandomForestClassifier(n_estimators=300, random_state=args.seed, n_jobs=-1)
    classifier.fit(train_x, train_y)
    predictions = classifier.predict(test_x)
    report = classification_report(
        test_y,
        predictions,
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    output = {
        "source": str(input_path),
        "label_column": label_column,
        "feature_count": len(feature_columns),
        "report": report,
        "note": "Embedding baseline only; not raw RGB image model training.",
    }
    (results_dir / "banknote_net_embedding_baseline.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "classifier": classifier,
            "label_encoder": encoder,
            "feature_columns": feature_columns,
            "label_column": label_column,
            "source": str(input_path),
        },
        models_dir / "banknote_net_embedding_classifier.joblib",
    )
    (models_dir / "banknote_net_embedding_labels.txt").write_text(
        "\n".join(encoder.classes_) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["macro avg"], indent=2))


if __name__ == "__main__":
    main()
