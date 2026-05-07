# License Plate OCR Training

This repository is a standalone OCR training project for cropped Korean license
plate images. It fine-tunes a TrOCR model to read text from already-cropped
plate images.

This project does not train a detector, vehicle model, YOLO bounding boxes, or
event logic.

## Deliverables

Required handoff output:

```text
artifacts/license_plate_trocr/
  config.json
  generation_config.json
  model.safetensors
  processor_config.json
  tokenizer.json
  tokenizer_config.json
artifacts/ocr_training_summary.md
```

The production app should load the final folder with:

```yaml
detection:
  license_plate_ocr_backend: trocr
  license_plate_ocr_model_source_dir: weights/license_plate_trocr
```

## Dataset

Training uses CSV files:

```text
data/train.csv
data/val.csv
data/test.csv
```

CSV format:

```csv
image_path,text
data/raw/images/01가0785.jpg,01가0785
```

`image_path` may be absolute or relative to this repository root.

The existing raw source format is also supported:

```text
data/raw/images/*.jpg
data/raw/labels/*.json
```

Each JSON label must contain:

```json
{"imagePath": "01가0785.jpg", "value": "01가0785", "id": "..."}
```

Build train/val/test CSV files from the raw dataset:

```bash
python scripts/validate_dataset.py --build-from-raw
```

Validate existing CSV files only:

```bash
python scripts/validate_dataset.py
```

## Label Normalization

Labels are normalized before validation and metric comparison:

- Unicode NFC
- remove spaces
- remove hyphens
- remove dots
- uppercase ASCII English
- keep Korean Hangul
- keep digits

The validator rejects blank labels and labels containing characters outside
digits, Hangul syllables/Jamo, and uppercase English.

## Environment

Use Python 3.10 or 3.11 in a separate virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The target local GPU is an RTX 3060 Laptop GPU with 6GB VRAM. The default
training settings are conservative:

- batch size 1
- gradient accumulation 8
- fp16 enabled when CUDA is used
- encoder frozen for the first run

## Train

Start from an existing production TrOCR folder when available:

```bash
python scripts/train_trocr.py ^
  --base-model ..\AI-CCTV-Factory\weights\license_plate_trocr ^
  --device cuda
```

If no local model is available and internet access is allowed, use a public base:

```bash
python scripts/train_trocr.py --base-model microsoft/trocr-large-printed --device cuda
```

Default output:

```text
runs/trocr/<run_name>/best/
runs/trocr/<run_name>/last/
artifacts/license_plate_trocr/
```

The artifact folder is saved with:

```python
processor.save_pretrained(output_dir)
model.save_pretrained(output_dir, safe_serialization=True)
```

## Evaluate

Evaluate on the held-out test CSV:

```bash
python scripts/evaluate_trocr.py --model artifacts/license_plate_trocr --csv data/test.csv --device cuda
```

Metrics reported:

- normalized exact match
- CER
- average edit distance
- per-length accuracy
- failure samples

## Sample Prediction

Run real CCTV crop samples:

```bash
python scripts/sample_predict.py ^
  --model artifacts/license_plate_trocr ^
  --source samples/real_cctv_crops ^
  --output artifacts/sample_predictions.csv ^
  --device cuda
```

If labels are available, pass a CSV:

```bash
python scripts/sample_predict.py ^
  --model artifacts/license_plate_trocr ^
  --csv data/test.csv ^
  --output artifacts/sample_predictions.csv ^
  --device cuda
```

## Handoff

Smoke test the exported folder:

```bash
python -c "from transformers import TrOCRProcessor, VisionEncoderDecoderModel; p='artifacts/license_plate_trocr'; TrOCRProcessor.from_pretrained(p, local_files_only=True); VisionEncoderDecoderModel.from_pretrained(p, local_files_only=True); print('loaded')"
```

Then copy the approved folder to production:

```bash
Copy-Item artifacts\license_plate_trocr ..\AI-CCTV-Factory\weights\license_plate_trocr -Recurse -Force
```

Do not call the OCR model ready until exported loading and real CCTV crop
prediction checks both pass.
