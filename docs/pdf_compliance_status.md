# CW2 PDF Compliance Status

Current status: not fully compliant until the online/generated dataset is replaced with locally captured photos.

Compliant parts already in the project:

- Required 10 class labels are configured.
- Dataset folders exist for train, validation, test, and pi_holdout.
- Metadata columns match the PDF method.
- Training, evaluation, TFLite conversion, Raspberry Pi inference, and packaging scripts exist.
- Packaging now runs `src/check_pdf_compliance.py` by default.

Remaining required work:

- Capture clear single-banknote photos for all 10 classes.
- Use front and back views under the same denomination label.
- Avoid watermark/specimen images and multi-note frames.
- Fill `data/metadata.csv` for every image.
- Keep near-duplicates from the same physical note/session in the same split.
- Use `pi_holdout` only after training and model selection.

Required class list:

```text
GBP_5
GBP_10
GBP_20
GBP_50
EUR_5
EUR_10
EUR_20
USD_1
USD_5
USD_10
```

Recommended final counts:

```text
train:       70 per class
validation: 15 per class
test:       15 per class
pi_holdout: 20 per class
```

Run this before packaging:

```bash
python src/check_pdf_compliance.py --data-dir data
```

Create ZIPs only after that command passes:

```bash
python src/package_submission.py
```
