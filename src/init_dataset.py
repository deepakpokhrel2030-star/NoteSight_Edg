"""Create the NoteSight Edg raw/split dataset folder structure."""

from __future__ import annotations

from pathlib import Path


SPLITS = ("raw", "train", "validation", "test", "pi_holdout")


def main() -> None:
    labels = [
        line.strip()
        for line in Path("pi_app/labels.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for split in SPLITS:
        for label in labels:
            (Path("data") / split / label).mkdir(parents=True, exist_ok=True)

    metadata = Path("data/metadata.csv")
    metadata.write_text(
        "filename,class,currency,denomination,note_id,side,lighting,angle,"
        "distance,background,camera,session,dataset_split\n",
        encoding="utf-8",
    )
    Path("data/class_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    print("Created dataset folders and metadata template under data/")


if __name__ == "__main__":
    main()
