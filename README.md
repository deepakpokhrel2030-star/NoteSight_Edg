# NoteSight Edg

NoteSight Edg is a Raspberry Pi 5 coursework project for offline banknote denomination recognition. It predicts currency and denomination from RGB images, assigns a confidence-aware review tier, displays the result on an SSD1306 OLED, and logs each prediction to CSV.

This project does not authenticate banknotes and must not be described as counterfeit detection.

## Structure

```text
data/
  raw/
  train/
  validation/
  test/
  pi_holdout/
  metadata.csv
src/
  run_image_pipeline.py
  train_baseline.py
  train_mobilenet.py
  evaluate.py
  convert_tflite.py
pi_app/
  camera_test.py
  inference.py
  oled.py
  notesight_edg_app.py
  edgevision_app.py
  config.json
  labels.txt
models/
results/
slides/
demo/
```

## Dataset

Place images under class-named folders:

```text
data/raw/GBP_5/*.jpg
data/train/GBP_5/*.jpg
data/validation/GBP_5/*.jpg
data/test/GBP_5/*.jpg
```

Use the same class folder names in every split. Complete `data/metadata.csv` for each image and keep `pi_holdout` separate from training, validation, and test images.

Suggested labels are in `pi_app/labels.txt`; confirm the final 10 classes with the module tutor before full collection.

Create the dataset folders:

```bash
python3 src/init_dataset.py
python3 src/create_collection_plan.py
```

Capture Raspberry Pi camera images into `data/raw`:

```bash
cd pi_app
python3 capture_dataset.py --class-name GBP_10 --note-id note01 --side front --lighting normal --angle straight
```

After completing `data/metadata.csv`, split raw images without mixing the same note/session group across train, validation and test:

```bash
python3 src/split_dataset.py --data-dir data
python3 src/check_dataset.py
python3 src/audit_dataset_quality.py --data-dir data
python3 src/check_pdf_compliance.py --data-dir data
```

The audit writes `results/dataset_quality_audit.csv`, `results/dataset_quality_summary.json`, and `results/dataset_contact_sheet.jpg` for the report and presentation.

## Laptop or Colab Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train the baseline:

```bash
python src/train_baseline.py --data-dir data
```

Train MobileNetV3-Small:

```bash
python src/train_mobilenet.py --data-dir data
```

Evaluate a trained model:

```bash
python src/evaluate.py --model models/mobilenetv3.keras --data-dir data/test
```

Convert the selected model:

```bash
python src/convert_tflite.py --model models/mobilenetv3.keras --data-dir data/train
```

Copy `models/model_int8.tflite` and `models/labels.txt` into `pi_app/` before running on the Pi.

Or run the full image pipeline after the local image dataset is ready:

```bash
python src/run_image_pipeline.py --data-dir data
```

This command intentionally stops if any class is empty.

## BankNote-Net Public Baseline

BankNote-Net is useful as a public embedding baseline. It is not a substitute for your local raw RGB image dataset.

Download it into `public_datasets/banknote-net`, then run:

```bash
python src/train_banknote_net_mlp.py \
  --input public_datasets/banknote-net/data/banknote_net.feather
```

If the Feather file is unavailable, use the CSV:

```bash
python src/train_banknote_net_mlp.py \
  --input public_datasets/banknote-net/data/banknote_net.csv
```

This saves `models/banknote_net_embedding_mlp.keras`, labels, feature metadata, and a report in `results/`.

## Raspberry Pi Setup

Install system packages:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip python3-opencv python3-picamera2 i2c-tools
```

Check the camera:

```bash
rpicam-hello
python pi_app/camera_test.py --output camera_test.jpg
```

Check I2C after wiring the OLED:

```bash
i2cdetect -y 1
```

Run the app from the `pi_app` directory:

```bash
cd pi_app
python notesight_edg_app.py
```

The app logs `timestamp_utc`, predicted class, confidence, tier, latency, brightness, blur, and quality reason to `pi_app/results_log.csv`.

## Review Tiers

Tier 1: high confidence and acceptable image quality.

Tier 2: moderate confidence or uncertainty.

Tier 3: low confidence or poor image quality.

Safe display wording is used throughout:

- `Visually consistent - physical checks advised`
- `Uncertain - inspect and capture again`
- `Manual review required`

## Submission ZIPs

After training, create the coursework ZIP files:

```bash
python src/package_submission.py
```

`package_submission.py` runs the PDF compliance check before creating ZIPs. If it fails, fix the dataset first rather than submitting generated or online-placeholder data.

This creates:

```text
submission/PokhrelDeepakB00916368_Code.zip
submission/PokhrelDeepakB00916368_Dataset.zip
```
