"""Build the CW2 10-class GBP/EUR/USD dataset from official online images.

The generated images are controlled augmentations of official/specimen source
images. This is useful when local capture is not possible, but it is weaker
evidence than a genuinely photographed Raspberry Pi dataset.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps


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
USER_AGENT = "Mozilla/5.0 NoteSightEdg-CW2"


@dataclass(frozen=True)
class SourceImage:
    label: str
    currency: str
    denomination: str
    side: str
    source_name: str
    source_url: str
    image_url: str


GBP_IMAGES = {
    "GBP_5": [
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/5e-var-2002-2002022.jpg"),
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/5e-1990-1990041.jpg"),
    ],
    "GBP_10": [
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/10seriesv.jpg"),
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/10e-1992123.jpg"),
    ],
    "GBP_20": [
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/20-series-f.jpg"),
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/20e-var-1999-1999085.jpg"),
    ],
    "GBP_50": [
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/50-series-f.png"),
        ("combined", "https://www.bankofengland.co.uk/-/media/boe/images/banknotes/withdrawn/50e-1994-1994086.jpg"),
    ],
}

USD_IMAGES = {
    "USD_1": [
        ("front", "https://www.uscurrency.gov/sites/default/files/denominations/1_1963-present-front-1_0.jpg"),
        ("back", "https://www.uscurrency.gov/sites/default/files/denominations/1_1963-present-back.jpg"),
    ],
    "USD_5": [
        ("front", "https://www.uscurrency.gov/sites/default/files/denominations/%245-FRN-2021-face.png"),
        ("back", "https://www.uscurrency.gov/sites/default/files/denominations/5_2008-present-back.jpg"),
    ],
    "USD_10": [
        ("front", "https://www.uscurrency.gov/sites/default/files/denominations/10_2006-present-front-v2.1-jpg.jpg"),
        ("back", "https://www.uscurrency.gov/sites/default/files/denominations/10_2006-present-back-v2.1.jpg"),
    ],
}


def fetch_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        return response.read()


def fetch_text(url: str) -> str:
    return fetch_bytes(url).decode("utf-8", errors="ignore")


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def download_image(url_or_path: str) -> Image.Image:
    path = Path(url_or_path)
    if path.exists():
        image = Image.open(path)
    else:
        image = Image.open(io.BytesIO(fetch_bytes(url_or_path)))
    return ImageOps.exif_transpose(image).convert("RGB")


def collect_gbp_sources(source_dir: Path) -> list[SourceImage]:
    sources: list[SourceImage] = []
    for label, images in GBP_IMAGES.items():
        denomination = label.split("_", 1)[1]
        for source_index, (side, image_url) in enumerate(images, start=1):
            extension = Path(image_url).suffix or ".jpg"
            output = source_dir / label / f"{label}_{side}_{source_index}{extension}"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(fetch_bytes(image_url))
            sources.append(SourceImage(label, "GBP", denomination, side, "Bank of England withdrawn banknote images", image_url, str(output)))
    return sources


def collect_usd_sources(source_dir: Path) -> list[SourceImage]:
    sources: list[SourceImage] = []
    for label, images in USD_IMAGES.items():
        denomination = label.split("_", 1)[1]
        for side, image_url in images:
            extension = Path(image_url.split("?", 1)[0]).suffix or ".jpg"
            output = source_dir / label / f"{label}_{side}{extension}"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(fetch_bytes(image_url))
            sources.append(SourceImage(label, "USD", denomination, side, "U.S. Currency Education Program", image_url, str(output)))
    return sources


def collect_eur_sources(source_dir: Path) -> list[SourceImage]:
    image_url = "https://upload.wikimedia.org/wikipedia/commons/6/68/All_Euro_banknotes.png"
    composite = download_image(image_url)
    # Crops from the clean composite: top Europa-series fan and bottom first-series fan.
    crops = {
        "EUR_5": [(820, 285, 1195, 880), (735, 1120, 1160, 1765)],
        "EUR_10": [(700, 220, 1085, 800), (600, 1070, 1015, 1645)],
        "EUR_20": [(560, 170, 960, 765), (500, 1030, 920, 1605)],
    }
    sources: list[SourceImage] = []
    for label, boxes in crops.items():
        denomination = label.split("_", 1)[1]
        for index, box in enumerate(boxes, start=1):
            output = source_dir / label / f"{label}_clean_composite_{index}.jpg"
            output.parent.mkdir(parents=True, exist_ok=True)
            composite.crop(box).save(output, quality=95)
            sources.append(SourceImage(label, "EUR", denomination, "front", "Wikimedia Commons clean euro composite", image_url, str(output)))
    return sources


def note_canvas(rng: random.Random, width: int = 720, height: int = 480) -> Image.Image:
    base_colours = [(235, 235, 226), (221, 226, 232), (226, 219, 211), (210, 218, 207)]
    canvas = Image.new("RGB", (width, height), rng.choice(base_colours))
    noise = Image.effect_noise((width, height), rng.uniform(8, 18)).convert("RGB")
    return ImageChops.add(canvas, noise, scale=2.0, offset=-60)


def watermark_regularisation(canvas: Image.Image, rng: random.Random) -> Image.Image:
    """Make specimen/watermark text an unreliable feature.

    Official images often contain diagonal SPECIMEN text. Covering and
    reintroducing varied bands/text prevents the model from treating that
    exact watermark pattern as a class-specific signal.
    """

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = canvas.size
    for _ in range(rng.randint(1, 3)):
        y = rng.randint(int(height * 0.28), int(height * 0.72))
        colour = rng.choice([(238, 238, 232), (210, 214, 216), (255, 255, 255), (70, 70, 70)])
        alpha = rng.randint(45, 115)
        line_width = rng.randint(18, 48)
        slope = rng.uniform(-0.55, 0.55)
        start = (-80, int(y - slope * width / 2))
        end = (width + 80, int(y + slope * width / 2))
        draw.line([start, end], fill=(*colour, alpha), width=line_width)

    if rng.random() < 0.55:
        text_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        text_draw = ImageDraw.Draw(text_overlay)
        text = rng.choice(["SPECIMEN", "SAMPLE", ""])
        if text:
            text_draw.text(
                (rng.randint(120, 260), rng.randint(190, 250)),
                text,
                fill=(70, 70, 70, rng.randint(45, 95)),
                anchor="mm",
            )
            text_overlay = text_overlay.rotate(rng.uniform(-35, 35), expand=False)
            overlay = Image.alpha_composite(overlay, text_overlay)

    return Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")


def augment(source: Image.Image, rng: random.Random, split: str) -> tuple[Image.Image, dict[str, str]]:
    image = source.copy()
    if rng.random() < 0.25:
        image = ImageOps.mirror(image)

    image = ImageEnhance.Color(image).enhance(rng.uniform(0.85, 1.20))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.25))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.70, 1.30))

    target_width = rng.randint(430, 650)
    ratio = target_width / image.width
    image = image.resize((target_width, max(1, int(image.height * ratio))), Image.Resampling.LANCZOS)
    angle = rng.uniform(-18, 18)
    image = image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)

    if rng.random() < 0.22:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.1)))

    canvas = note_canvas(rng)
    x = rng.randint(10, max(10, canvas.width - image.width - 10))
    y = rng.randint(10, max(10, canvas.height - image.height - 10))
    canvas.paste(image, (x, y))

    if rng.random() < 0.18:
        overlay = Image.new("RGB", canvas.size, (255, 255, 255))
        mask = Image.new("L", canvas.size, 0)
        mx = rng.randint(80, canvas.width - 80)
        for offset in range(-15, 16):
            for yy in range(canvas.height):
                xx = mx + int(0.28 * yy) + offset
                if 0 <= xx < canvas.width:
                    mask.putpixel((xx, yy), max(0, 120 - abs(offset) * 5))
        canvas = Image.composite(overlay, canvas, mask)

    if rng.random() < 0.16:
        ox = rng.randint(60, canvas.width - 180)
        oy = rng.randint(60, canvas.height - 140)
        ow = rng.randint(50, 130)
        oh = rng.randint(35, 100)
        patch = Image.new("RGB", (ow, oh), rng.choice([(35, 35, 35), (245, 245, 235), (190, 190, 180)]))
        canvas.paste(patch, (ox, oy))

    final = canvas.resize((224, 224), Image.Resampling.LANCZOS)
    lighting = "bright" if rng.random() < 0.33 else "dim" if rng.random() < 0.5 else "normal"
    return final, {
        "lighting": lighting,
        "angle": "angled" if abs(angle) > 6 else "straight",
        "distance": "near" if target_width > 575 else "far" if target_width < 490 else "medium",
        "background": "synthetic_plain" if split != "pi_holdout" else "synthetic_holdout",
    }


def split_source(sources: list[SourceImage], split: str, index: int) -> SourceImage:
    if split in {"validation", "test", "pi_holdout"}:
        side_sources = [source for source in sources if source.side == "back"]
        if side_sources:
            return side_sources[index % len(side_sources)]
    return sources[index % len(sources)]


def build_dataset(data_dir: Path, source_dir: Path, seed: int) -> None:
    for split in ("raw", "train", "validation", "test", "pi_holdout"):
        reset_dir(data_dir / split)
    reset_dir(source_dir)

    sources = collect_gbp_sources(source_dir) + collect_eur_sources(source_dir) + collect_usd_sources(source_dir)
    by_label: dict[str, list[SourceImage]] = {label: [] for label in LABELS}
    for source in sources:
        by_label[source.label].append(source)
    missing = [label for label, label_sources in by_label.items() if not label_sources]
    if missing:
        raise RuntimeError(f"Missing source images for: {', '.join(missing)}")

    rows: list[dict[str, str]] = []
    source_images = {source.image_url: download_image(source.image_url) for source in sources}
    rng = random.Random(seed)
    for label in LABELS:
        currency, denomination = label.split("_", 1)
        for split, count in TARGET_COUNTS.items():
            for index in range(1, count + 1):
                source = split_source(by_label[label], split, index)
                image, meta = augment(source_images[source.image_url], rng, split)
                filename = f"{label}_{split}_{index:04d}.jpg"
                output = data_dir / split / label / filename
                output.parent.mkdir(parents=True, exist_ok=True)
                image.save(output, quality=92)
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
                        "camera": "online_official_image_augmented",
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
        "Online no-watermark banknote images from Bank of England withdrawn-note pages, U.S. Currency Education Program pages, and a Wikimedia Commons euro banknote composite. "
        "Images were augmented into controlled RGB training, validation, test, and Raspberry Pi holdout-style samples.\n\n"
        "Collection limitation:\n"
        "This dataset was generated from online official images because local photography was not performed. It is weaker than the preferred Raspberry Pi/smartphone collection method and should be declared as shared/online data. "
        "The split is not independent at physical-note level because many generated samples derive from the same official source images.\n\n"
        "Recognition limitation:\n"
        "The images support denomination recognition and visual consistency screening only. They do not provide UV, magnetic, tactile, substrate, or counterfeit authentication evidence.\n",
        encoding="utf-8",
    )
    print(f"Built {len(rows)} images from {len(sources)} official source images")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--source-dir", default="public_datasets/official_banknotes/source_images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(Path(args.data_dir), Path(args.source_dir), args.seed)


if __name__ == "__main__":
    main()
