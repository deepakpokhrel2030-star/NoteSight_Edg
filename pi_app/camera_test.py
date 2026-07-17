"""Capture a test image from the Raspberry Pi Camera.

Run on the Raspberry Pi after checking that `rpicam-hello` works.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def capture_with_picamera2(output_path: Path, warmup_seconds: float) -> None:
    from picamera2 import Picamera2

    camera = Picamera2()
    config = camera.create_still_configuration(main={"format": "RGB888"})
    camera.configure(config)
    camera.start()
    time.sleep(warmup_seconds)
    frame_rgb = camera.capture_array()
    camera.stop()

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), frame_bgr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture one Pi Camera frame.")
    parser.add_argument("--output", default="camera_test.jpg", help="Output image path.")
    parser.add_argument("--warmup", type=float, default=1.0, help="Camera warmup seconds.")
    args = parser.parse_args()

    output_path = Path(args.output)
    capture_with_picamera2(output_path, args.warmup)
    print(f"Saved camera test image to {output_path.resolve()}")


if __name__ == "__main__":
    main()
