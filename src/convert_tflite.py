"""Convert the selected NoteSight Edg Keras model to Float32 and INT8 TFLite."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from dataset import load_image_dataset


def representative_data(dataset):
    for images, _ in dataset.take(100):
        for image in images:
            yield [tf.expand_dims(tf.cast(image, tf.float32), 0)]


def convert_float32(model_path: Path, output_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.models.load_model(model_path))
    output_path.write_bytes(converter.convert())


def convert_int8(model_path: Path, output_path: Path, representative_dataset) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.models.load_model(model_path))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_data(representative_dataset)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    output_path.write_bytes(converter.convert())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default="data/train")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    model_path = Path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    representative_dataset = load_image_dataset(args.data_dir, batch_size=args.batch_size, shuffle=True)

    convert_float32(model_path, output_dir / "model_float32.tflite")
    convert_int8(model_path, output_dir / "model_int8.tflite", representative_dataset)
    print(f"Saved TFLite models in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
