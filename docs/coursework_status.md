# NoteSight Edg Coursework Status

## Completed in this workspace

- Project folder structure from the PDF.
- Metadata template and class labels.
- Raspberry Pi camera capture test script.
- Raspberry Pi dataset capture script.
- OLED display wrapper with terminal fallback.
- TFLite inference app with blur/brightness quality gate.
- Confidence tier logic using safe non-authentication wording.
- CSV logging for live Pi predictions.
- Baseline CNN training script for local RGB images.
- MobileNetV3-Small transfer learning script for local RGB images.
- Evaluation script with classification report and confusion matrix.
- TFLite Float32 and INT8 conversion script.
- BankNote-Net public embedding baseline and compact trained MLP model.
- Submission ZIP packager.

## Cannot be completed without your physical work

- The final RGB image model cannot be trained until banknote photos exist in `data/train`, `data/validation`, and `data/test`.
- Raspberry Pi camera and OLED testing must be run on the actual Raspberry Pi 5 hardware.
- Demo video and live presentation evidence must be recorded by you with the hardware visible.

## Current trained model

`models/banknote_net_embedding_mlp.keras` is trained from BankNote-Net embeddings.

This is valid as a public baseline experiment only. It is not the final MobileNetV3 image classifier and cannot run directly on raw camera frames.

## Exact next command after adding photos

```bash
source .venv/bin/activate
python src/check_dataset.py
python src/run_image_pipeline.py --data-dir data
python src/package_submission.py
```
