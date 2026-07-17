"""Build the best available online 10-class CW2 dataset.

Sources are chosen to avoid visible specimen/watermark text and multi-note
training frames:
- GBP: Bank of England King Charles front/back note images.
- EUR: Wikimedia single-denomination euro bill images, cropped to one note.
- USD: Kaggle USD Bill Classification Dataset.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import kagglehub
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps


LABELS = (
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
)
TARGET_COUNTS = {"train": 70, "validation": 15, "test": 15, "pi_holdout": 20}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
USER_AGENT = "Mozilla/5.0 NoteSightEdg-CW2"


GBP_IMAGES = {
    "GBP_5": [
        ("front", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/kc-5-pound.jpg"),
        ("back", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/5back.jpg"),
    ],
    "GBP_10": [
        ("front", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/kc-10-pound.jpg"),
        ("back", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/10back.jpg"),
    ],
    "GBP_20": [
        ("front", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/kc-20-pound.jpg"),
        ("back", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/20back.jpg"),
    ],
    "GBP_50": [
        ("front", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/kc-50-pound.jpg"),
        ("back", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/king-charles/50back.jpg"),
    ],
}

EUR_IMAGES = {
    "EUR_5": ("https://upload.wikimedia.org/wikipedia/commons/0/00/5_euro_bill.jpg", ((0, 0.02, 1, 0.48), (0, 0.44, 1, 0.93))),
    "EUR_10": ("https://upload.wikimedia.org/wikipedia/commons/3/3d/10_euro_bill.jpg", ((0, 0.02, 1, 0.48), (0, 0.44, 1, 0.93))),
    "EUR_20": ("https://upload.wikimedia.org/wikipedia/commons/b/b5/20_euro_bill.jpg", ((0, 0.02, 1, 0.48), (0, 0.44, 1, 0.93))),
}

USD_DIRS = {
    "USD_1": "1 Dollar",
    "USD_5": "5 Dollar",
    "USD_10": "10 Dollar",
}


@dataclass(frozen=True)
class SourceImage:
    label: str
    currency: str
    denomination: str
    side: str
    source_name: str
    source_url: str
    path: Path


def fetch_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        return response.read()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def save_download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fetch_bytes(url))


def collect_gbp_sources(source_dir: Path) -> list[SourceImage]:
    sources: list[SourceImage] = []
    for label, entries in GBP_IMAGES.items():
        currency, denomination = label.split("_", 1)
        for side, url in entries:
            path = source_dir / label / f"{label}_{side}.jpg"
            save_download(url, path)
            sources.append(SourceImage(label, currency, denomination, side, "Bank of England King Charles banknote images", url, path))
    return sources


def collect_eur_sources(source_dir: Path) -> list[SourceImage]:
    sources: list[SourceImage] = []
    for label, (url, crop_boxes) in EUR_IMAGES.items():
        currency, denomination = label.split("_", 1)
        original = Image.open(io.BytesIO(fetch_bytes(url))).convert("RGB")
        width, height = original.size
        for index, box in enumerate(crop_boxes, start=1):
            left, top, right, bottom = box
            crop = original.crop((int(left * width), int(top * height), int(right * width), int(bottom * height)))
            path = source_dir / label / f"{label}_single_note_{index}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(path, quality=95)
            side = "front" if index == 1 else "back"
            sources.append(SourceImage(label, currency, denomination, side, "Wikimedia Commons euro bill image cropped to one note", url, path))
    return sources


def collect_usd_sources(source_dir: Path, max_sources_per_class: int, seed: int) -> list[SourceImage]:
    kaggle_root = Path(kagglehub.dataset_download("aishwaryatechie/usd-bill-classification-dataset")) / "USA currency"
    rng = random.Random(seed)
    sources: list[SourceImage] = []
    for label, folder_name in USD_DIRS.items():
        currency, denomination = label.split("_", 1)
        candidates = [
            path
            for path in (kaggle_root / folder_name).rglob("*")
            if path.suffix.lower() in IMAGE_SUFFIXES
        ]
        rng.shuffle(candidates)
        for index, image_path in enumerate(candidates[:max_sources_per_class], start=1):
            try:
                image = load_rgb(image_path)
                if min(image.size) < 120:
                    continue
            except Exception:
                continue
            path = source_dir / label / f"{label}_kaggle_{index:04d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, quality=95)
            sources.append(SourceImage(label, currency, denomination, "unknown", "Kaggle USD Bill Classification Dataset", str(image_path), path))
    return sources


def background(rng: random.Random, size: tuple[int, int] = (720, 480)) -> Image.Image:
    colours = [(232, 232, 225), (218, 222, 228), (226, 219, 211), (214, 219, 210), (238, 236, 230)]
    canvas = Image.new("RGB", size, rng.choice(colours))
    noise = Image.effect_noise(size, rng.uniform(4, 10)).convert("RGB")
    return ImageChops.add(canvas, noise, scale=2.5, offset=-45)


def fit_note_on_canvas(note: Image.Image, rng: random.Random, split: str) -> tuple[Image.Image, dict[str, str]]:
    note = ImageOps.contain(note, (650, 380), Image.Resampling.LANCZOS)
    if rng.random() < 0.15:
        note = ImageOps.mirror(note)
    note = ImageEnhance.Color(note).enhance(rng.uniform(0.88, 1.14))
    note = ImageEnhance.Contrast(note).enhance(rng.uniform(0.90, 1.18))
    brightness_factor = rng.uniform(0.78, 1.24)
    note = ImageEnhance.Brightness(note).enhance(brightness_factor)

    scale = rng.uniform(0.82, 1.08)
    note = note.resize((max(1, int(note.width * scale)), max(1, int(note.height * scale))), Image.Resampling.LANCZOS)
    angle = rng.uniform(-12, 12)
    note = note.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(240, 240, 235))
    if rng.random() < 0.12:
        note = note.filter(ImageFilter.GaussianBlur(rng.uniform(0.25, 0.75)))

    canvas = background(rng)
    note = ImageOps.contain(note, (canvas.width - 40, canvas.height - 40), Image.Resampling.LANCZOS)
    x = rng.randint(20, max(20, canvas.width - note.width - 20))
    y = rng.randint(20, max(20, canvas.height - note.height - 20))
    canvas.paste(note, (x, y))

    if rng.random() < 0.08:
        ox = rng.randint(max(1, x), max(1, min(canvas.width - 50, x + note.width - 40)))
        oy = rng.randint(max(1, y), max(1, min(canvas.height - 40, y + note.height - 30)))
        canvas.paste(Image.new("RGB", (rng.randint(25, 70), rng.randint(20, 55)), rng.choice([(50, 50, 50), (245, 245, 235)])), (ox, oy))

    final = canvas.resize((224, 224), Image.Resampling.LANCZOS)
    lighting = "bright" if brightness_factor > 1.08 else "dim" if brightness_factor < 0.9 else "normal"
    return final, {
        "lighting": lighting,
        "angle": "angled" if abs(angle) > 5 else "straight",
        "distance": "near" if scale > 1.0 else "far" if scale < 0.9 else "medium",
        "background": "synthetic_plain" if split != "pi_holdout" else "synthetic_holdout",
    }


def split_source(sources: list[SourceImage], split: str, index: int, rng: random.Random) -> SourceImage:
    if split in {"validation", "test", "pi_holdout"} and any(source.side == "back" for source in sources):
        side_sources = [source for source in sources if source.side == "back"]
        return side_sources[index % len(side_sources)]
    return rng.choice(sources)


def build_dataset(data_dir: Path, source_dir: Path, seed: int, max_usd_sources: int) -> None:
    for split in ("raw", "train", "validation", "test", "pi_holdout"):
        reset_dir(data_dir / split)
    reset_dir(source_dir)

    sources = (
        collect_gbp_sources(source_dir)
        + collect_eur_sources(source_dir)
        + collect_usd_sources(source_dir, max_usd_sources, seed)
    )
    by_label: dict[str, list[SourceImage]] = {label: [] for label in LABELS}
    for source in sources:
        by_label[source.label].append(source)
    missing = [label for label, label_sources in by_label.items() if not label_sources]
    if missing:
        raise RuntimeError(f"Missing source images for: {', '.join(missing)}")

    rng = random.Random(seed)
    image_cache = {source.path: load_rgb(source.path) for source in sources}
    rows: list[dict[str, str]] = []
    for label in LABELS:
        currency, denomination = label.split("_", 1)
        for split, count in TARGET_COUNTS.items():
            for index in range(1, count + 1):
                source = split_source(by_label[label], split, index, rng)
                image, meta = fit_note_on_canvas(image_cache[source.path], rng, split)
                filename = f"{label}_{split}_{index:04d}.jpg"
                output = data_dir / split / label / filename
                output.parent.mkdir(parents=True, exist_ok=True)
                image.save(output, quality=93)
                rows.append(
                    {
                        "filename": filename,
                        "class": label,
                        "currency": currency,
                        "denomination": denomination,
                        "note_id": f"{label}_online_source",
                        "side": source.side,
                        "lighting": meta["lighting"],
                        "angle": meta["angle"],
                        "distance": meta["distance"],
                        "background": meta["background"],
                        "camera": "online_dataset_augmented",
                        "session": source.source_name,
                        "dataset_split": split,
                        "source_url": source.source_url,
                    }
                )

    labels_text = "\n".join(LABELS) + "\n"
    (data_dir / "class_labels.txt").write_text(labels_text, encoding="utf-8")
    Path("pi_app/labels.txt").write_text(labels_text, encoding="utf-8")
    with (data_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (data_dir / "dataset_readme.txt").write_text(
        "Dataset purpose:\n"
        "Multi-currency banknote denomination recognition for the CW2 NoteSight Edg project.\n\n"
        "Classes:\n"
        "GBP 5, 10, 20, 50; EUR 5, 10, 20; USD 1, 5, 10.\n\n"
        "Image source:\n"
        "Best available online sources found for each currency: Bank of England King Charles front/back images for GBP, Wikimedia Commons euro bill images cropped to one note, and the Kaggle USD Bill Classification Dataset for USD. Generated images contain one visible banknote per frame.\n\n"
        "Collection limitation:\n"
        "This is an online-derived augmented dataset because local photography was not performed. It is weaker than the preferred Raspberry Pi/smartphone collection method and should be declared as shared/online data. Some classes derive from fewer original source images than others.\n\n"
        "Recognition limitation:\n"
        "The images support denomination recognition and visual consistency screening only. They do not provide UV, magnetic, tactile, substrate, or counterfeit authentication evidence.\n",
        encoding="utf-8",
    )
    print(f"Built {len(rows)} images from {len(sources)} clean online source images")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--source-dir", default="public_datasets/best_online_banknotes/source_images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-usd-sources", type=int, default=160)
    args = parser.parse_args()
    build_dataset(Path(args.data_dir), Path(args.source_dir), args.seed, args.max_usd_sources)


if __name__ == "__main__":
    main()
