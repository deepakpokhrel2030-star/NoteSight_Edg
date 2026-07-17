"""Create a capture checklist for the CW2 banknote dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


LABELS = [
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
]
SIDES = ("front", "back")
LIGHTING = ("bright", "normal", "dim")
ANGLES = ("straight", "angled")
DISTANCES = ("near", "medium", "far")
BACKGROUNDS = ("plain", "patterned")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/collection_plan.csv")
    parser.add_argument("--target-per-class", type=int, default=120)
    args = parser.parse_args()

    rows = []
    for label in LABELS:
        currency, denomination = label.split("_", 1)
        index = 1
        for side in SIDES:
            for lighting in LIGHTING:
                for angle in ANGLES:
                    for distance in DISTANCES:
                        for background in BACKGROUNDS:
                            rows.append(
                                {
                                    "class": label,
                                    "currency": currency,
                                    "denomination": denomination,
                                    "target_image": index,
                                    "side": side,
                                    "lighting": lighting,
                                    "angle": angle,
                                    "distance": distance,
                                    "background": background,
                                    "note_id": "",
                                    "session": "",
                                    "captured": "no",
                                }
                            )
                            index += 1
                            if index > args.target_per_class:
                                break
                        if index > args.target_per_class:
                            break
                    if index > args.target_per_class:
                        break
                if index > args.target_per_class:
                    break
            if index > args.target_per_class:
                break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} planned captures to {output}")


if __name__ == "__main__":
    main()
