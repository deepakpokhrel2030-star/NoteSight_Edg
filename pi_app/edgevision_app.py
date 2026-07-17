"""Live Raspberry Pi application for NoteSight Edg banknote recognition."""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from inference import NoteSightEdgModel, load_config
from oled import DisplayMessage, OledDisplay


def append_log(log_path: Path, prediction) -> None:
    exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(
                [
                    "timestamp_utc",
                    "predicted_class",
                    "confidence",
                    "tier",
                    "latency_ms",
                    "brightness",
                    "blur_variance",
                    "quality_reason",
                ]
            )
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(),
                prediction.predicted_class,
                f"{prediction.confidence:.6f}",
                prediction.tier,
                f"{prediction.latency_ms:.2f}",
                f"{prediction.quality.brightness:.2f}",
                f"{prediction.quality.blur_variance:.2f}",
                prediction.quality.reason,
            ]
        )


def run() -> None:
    from picamera2 import Picamera2

    base_dir = Path(__file__).resolve().parent
    config = load_config(base_dir / "config.json")
    model = NoteSightEdgModel(base_dir / config["model_path"], base_dir / config["labels_path"], config)
    display = OledDisplay(enabled=bool(config.get("oled_enabled", True)))
    log_path = base_dir / config["log_path"]

    camera = Picamera2()
    camera.configure(camera.create_preview_configuration(main={"format": "RGB888"}))
    camera.start()
    time.sleep(float(config.get("camera_warmup_seconds", 1.0)))

    display.show_text(["NoteSight Edg", "Ready"])
    print("Press Ctrl+C to stop.")

    try:
        while True:
            frame_rgb = camera.capture_array()
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            prediction = model.predict(frame_bgr)
            append_log(log_path, prediction)
            display.show_prediction(
                DisplayMessage(
                    predicted_class=prediction.predicted_class,
                    confidence=prediction.confidence,
                    tier=prediction.tier,
                    wording=prediction.wording,
                )
            )
            print(
                f"{prediction.predicted_class} "
                f"{prediction.confidence:.3f} {prediction.tier} "
                f"{prediction.latency_ms:.1f} ms "
                f"quality={prediction.quality.reason}"
            )
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopping NoteSight Edg.")
    finally:
        camera.stop()


if __name__ == "__main__":
    run()
