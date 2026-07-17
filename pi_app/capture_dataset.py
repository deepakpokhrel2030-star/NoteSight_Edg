"""Capture labelled banknote images with Picamera2."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import sleep


VALID_CLASSES = {
    "GBP_5",
    "GBP_10",
    "GBP_20",
    "GBP_50",
    "EUR_5",
    "EUR_10",
    "EUR_20",
    "USD_1",
    "USD_5",
    "USD_10",
}
METADATA_COLUMNS = [
    "filename",
    "class",
    "currency",
    "denomination",
    "note_id",
    "side",
    "lighting",
    "angle",
    "distance",
    "background",
    "camera",
    "session",
    "dataset_split",
]


def next_index(output_dir: Path, class_name: str, note_id: str) -> int:
    existing = sorted(output_dir.glob(f"{class_name}_{note_id}_*.jpg"))
    return len(existing) + 1


def append_metadata(data_root: Path, row: dict[str, str]) -> None:
    metadata_path = data_root / "metadata.csv"
    exists = metadata_path.exists() and metadata_path.stat().st_size > 0
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-name", required=True, help="Example: GBP_10")
    parser.add_argument("--note-id", required=True, help="Example: note01")
    parser.add_argument("--side", default="front", choices=["front", "back"])
    parser.add_argument("--lighting", default="normal")
    parser.add_argument("--angle", default="straight")
    parser.add_argument("--distance", default="medium")
    parser.add_argument("--background", default="plain")
    parser.add_argument("--camera", default="PiCamera")
    parser.add_argument("--session", default="session1")
    parser.add_argument("--dataset-split", default="", choices=["", "train", "validation", "test", "pi_holdout"])
    parser.add_argument("--output-root", default="../data/raw")
    args = parser.parse_args()

    if args.class_name not in VALID_CLASSES:
        raise SystemExit(f"Unsupported class {args.class_name}. Expected one of: {', '.join(sorted(VALID_CLASSES))}")

    from picamera2 import Picamera2

    output_root = Path(args.output_root)
    data_root = output_root.parent if output_root.name == "raw" else Path("../data")
    output_dir = output_root / args.class_name
    output_dir.mkdir(parents=True, exist_ok=True)
    currency, denomination = args.class_name.split("_", 1)

    camera = Picamera2()
    camera.configure(camera.create_still_configuration(main={"size": (1280, 720)}))
    camera.start()
    sleep(2)

    image_number = next_index(output_dir, args.class_name, args.note_id)
    try:
        while True:
            command = input("Position the banknote and press Enter to capture, or type q to stop: ").strip().lower()
            if command == "q":
                break
            filename = (
                f"{args.class_name}_{args.note_id}_{args.side}_{args.lighting}_"
                f"{args.angle}_{args.distance}_{args.background}_{image_number:04d}.jpg"
            )
            output_path = output_dir / filename
            camera.capture_file(str(output_path))
            append_metadata(
                data_root,
                {
                    "filename": filename,
                    "class": args.class_name,
                    "currency": currency,
                    "denomination": denomination,
                    "note_id": args.note_id,
                    "side": args.side,
                    "lighting": args.lighting,
                    "angle": args.angle,
                    "distance": args.distance,
                    "background": args.background,
                    "camera": args.camera,
                    "session": args.session,
                    "dataset_split": args.dataset_split,
                },
            )
            print(f"Saved: {output_path}")
            image_number += 1
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
