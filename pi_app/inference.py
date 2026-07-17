"""TensorFlow Lite inference utilities for NoteSight Edg."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class QualityResult:
    ok: bool
    brightness: float
    blur_variance: float
    reason: str


@dataclass
class Prediction:
    predicted_class: str
    confidence: float
    tier: str
    wording: str
    latency_ms: float
    quality: QualityResult


SAFE_WORDING = {
    "Tier 1": "Visually consistent - physical checks advised",
    "Tier 2": "Uncertain - inspect and capture again",
    "Tier 3": "Manual review required",
}


def load_config(path: str | Path = "config.json") -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_labels(path: str | Path) -> list[str]:
    labels = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [label for label in labels if label]


def image_quality(frame_bgr: np.ndarray, config: dict) -> QualityResult:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < float(config["brightness_min"]):
        return QualityResult(False, brightness, blur_variance, "too_dark")
    if brightness > float(config["brightness_max"]):
        return QualityResult(False, brightness, blur_variance, "too_bright")
    if blur_variance < float(config["blur_min_variance"]):
        return QualityResult(False, brightness, blur_variance, "too_blurry")
    return QualityResult(True, brightness, blur_variance, "ok")


def preprocess(frame_bgr: np.ndarray, input_details: dict, config: dict) -> np.ndarray:
    width = int(config["image_width"])
    height = int(config["image_height"])
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_AREA)

    dtype = input_details["dtype"]
    if dtype == np.uint8 or dtype == np.int8:
        scale, zero_point = input_details["quantization"]
        if scale == 0:
            return np.expand_dims(resized.astype(dtype), axis=0)
        quantized = resized.astype(np.float32)
        quantized = (quantized / scale + zero_point).round()
        info = np.iinfo(dtype)
        quantized = np.clip(quantized, info.min, info.max).astype(dtype)
        return np.expand_dims(quantized, axis=0)

    return np.expand_dims(resized.astype(np.float32), axis=0)


def dequantize_output(output: np.ndarray, output_details: dict) -> np.ndarray:
    dtype = output_details["dtype"]
    if dtype == np.uint8 or dtype == np.int8:
        scale, zero_point = output_details["quantization"]
        if scale:
            output = (output.astype(np.float32) - zero_point) * scale
    return np.squeeze(output).astype(np.float32)


def softmax_if_needed(scores: np.ndarray) -> np.ndarray:
    if np.isclose(np.sum(scores), 1.0, atol=1e-3) and np.all(scores >= 0):
        return scores
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def confidence_tier(confidence: float, quality_ok: bool, config: dict) -> str:
    if not quality_ok:
        return "Tier 3"
    if confidence >= float(config["tier1_threshold"]):
        return "Tier 1"
    if confidence >= float(config["tier2_threshold"]):
        return "Tier 2"
    return "Tier 3"


class NoteSightEdgModel:
    def __init__(self, model_path: str | Path, labels_path: str | Path, config: dict) -> None:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter

        self.config = config
        self.labels = load_labels(labels_path)
        self.interpreter = Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]

    def predict(self, frame_bgr: np.ndarray) -> Prediction:
        quality = image_quality(frame_bgr, self.config)
        model_input = preprocess(frame_bgr, self.input_details, self.config)

        start = time.perf_counter()
        self.interpreter.set_tensor(self.input_details["index"], model_input)
        self.interpreter.invoke()
        latency_ms = (time.perf_counter() - start) * 1000.0

        raw_output = self.interpreter.get_tensor(self.output_details["index"])
        probabilities = softmax_if_needed(dequantize_output(raw_output, self.output_details))
        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        predicted_class = self.labels[class_index] if class_index < len(self.labels) else str(class_index)
        tier = confidence_tier(confidence, quality.ok, self.config)

        return Prediction(
            predicted_class=predicted_class,
            confidence=confidence,
            tier=tier,
            wording=SAFE_WORDING[tier],
            latency_ms=latency_ms,
            quality=quality,
        )


EdgeVisionModel = NoteSightEdgModel
