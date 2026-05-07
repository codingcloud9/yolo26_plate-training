# License Plate OCR Training Agent Instructions

## Goal

Train an OCR model that reads the text from **already-cropped license plate images** and produce a deployable TrOCR model folder for the AI-CCTV-Factory application.

This task is for OCR only:

- Input: cropped license plate image.
- Output: normalized license plate text, for example `12가3456` or `123가4567`.
- Not included: license plate detection, vehicle detection, full-frame bounding box training, or event logic.

The detector already finds/crops plates well enough. Do not create another YOLO detector unless explicitly asked.

## Target Application Contract

The production app loads OCR from this config:

```yaml
detection:
  license_plate_ocr_model_weights: weights/license_plate_ocr.pt
  license_plate_ocr_model_source_dir: weights/license_plate_trocr
  license_plate_ocr_backend: trocr
```

The safest deployable output is a Hugging Face/Transformers folder:

```text
weights/license_plate_trocr/
  config.json
  generation_config.json
  model.safetensors
  processor_config.json
  tokenizer.json
  tokenizer_config.json
```

The app calls:

```python
TrOCRProcessor.from_pretrained(model_dir, local_files_only=True)
VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True)
```

Therefore the final OCR model must be saved with:

```python
processor.save_pretrained(output_dir)
model.save_pretrained(output_dir, safe_serialization=True)
```

Do not hand off only a training checkpoint unless it can be loaded by the production app without code changes.

## Project Isolation

Create a separate OCR training project outside the production app folder.

Recommended folder:

```text
license-plate-ocr-training/
```

Keep all data preparation, training code, logs, notebooks, and checkpoints in that project.

Only copy the final approved model folder into the production app:

```text
AI-CCTV-Factory/weights/license_plate_trocr/
```

## Required Deliverables

Produce:

```text
license-plate-ocr-training/
  README.md
  requirements.txt
  data/
    train.csv
    val.csv
    test.csv
  scripts/
    validate_dataset.py
    train_trocr.py
    evaluate_trocr.py
    sample_predict.py
  runs/
  artifacts/
    license_plate_trocr/
      config.json
      generation_config.json
      model.safetensors
      processor_config.json
      tokenizer.json
      tokenizer_config.json
    ocr_training_summary.md
```

Final handoff artifact:

```text
artifacts/license_plate_trocr/
```

## Dataset Format

Use cropped plate images with exact text labels.

CSV format:

```csv
image_path,text
datasets/plate_ocr/images/train/000001.png,12가3456
datasets/plate_ocr/images/train/000002.png,123가4567
```

Create separate CSV files:

```text
data/train.csv
data/val.csv
data/test.csv
```

Each `image_path` may be absolute or relative to the OCR training project root.

## Label Rules

Labels must be human-verified ground truth. Do not use the current OCR model output as labels.

Normalize labels before training:

- remove spaces
- remove hyphens
- remove dots
- remove region text if the production output should not include it
- keep Korean plate Hangul characters
- keep digits
- use uppercase English only if English appears

Examples:

```text
12가 3456 -> 12가3456
123-가-4567 -> 123가4567
서울12가3456 -> 12가3456, only if the app should ignore region text
```

The app currently accepts roughly 6 to 12 characters and requires at least four digits. Keep labels aligned with that behavior unless the production logic is changed.

## Image Rules

Training images must match production OCR input.

Use cropped license plate images, not full CCTV frames.

Recommended crop style:

- include the whole plate
- avoid cutting off plate borders or characters
- allow a small margin around the plate
- include realistic blur, glare, angle, nighttime, and low-resolution examples
- include both successful and difficult CCTV cases

Do not train mainly on clean synthetic or web images if production input is low-quality CCTV.

If the detector crop is often loose or tilted, include similar loose/tilted crops in training.

## Dataset Split Rules

CCTV frames are repetitive. Do not randomly split adjacent frames from the same vehicle into both train and validation.

Split by one of these when possible:

- source video
- camera
- date/time block
- vehicle pass sequence

Recommended split:

- train: 80%
- val: 15%
- test: 5%

The test set must contain real held-out CCTV crops that were not used for model selection.

## Dataset Validation

Before training, `scripts/validate_dataset.py` must verify:

- every CSV row has an existing image
- every image can be opened by PIL/OpenCV
- every text label is non-empty
- labels contain only allowed characters
- duplicate image paths are removed
- duplicate or near-duplicate crops are not split across train/val/test
- extremely small images are reported
- unreadable or ambiguous plates are excluded or marked for manual review

Do not start training until validation passes.

## Environment

Use a separate virtual environment.

Recommended dependencies:

```text
torch
transformers
accelerate
safetensors
pillow
opencv-python
pandas
tqdm
jiwer
```

If internet access is unavailable, use the existing production model folder as the base model:

```text
AI-CCTV-Factory/weights/license_plate_trocr/
```

If internet access is available and a smaller model is needed, compare against a smaller printed-text TrOCR base model, but the final artifact still must be saved in the same `license_plate_trocr/` folder format.

## Hardware Constraints

The target local machine has an RTX 3060 Laptop GPU with 6GB VRAM.

The existing TrOCR model is large, so use conservative settings:

- `fp16=True`
- `per_device_train_batch_size=1`
- `gradient_accumulation_steps=8` or higher
- freeze the encoder for the first run
- keep image size handled by the processor
- use early stopping

If VRAM fails:

- keep encoder frozen
- reduce batch size to 1
- increase gradient accumulation
- disable beam search during training/evaluation loops where possible
- use a smaller base model if allowed

## Training Strategy

Start with fine-tuning the existing OCR model, not training from scratch.

Baseline approach:

1. Load processor and model from the existing `license_plate_trocr` folder.
2. Freeze the encoder.
3. Fine-tune decoder/cross-attention on cropped plate labels.
4. Evaluate normalized exact match and CER.
5. If results plateau, unfreeze only the last encoder blocks and train briefly with a lower learning rate.

Recommended starting hyperparameters:

```text
epochs: 10 to 30
learning_rate: 5e-5 with frozen encoder
learning_rate_after_unfreeze: 1e-5
batch_size: 1
gradient_accumulation_steps: 8
fp16: true
eval_strategy: epoch
save_strategy: epoch
metric_for_best_model: normalized_exact_match
greater_is_better: true
```

Do not judge success from loss alone.

## Metrics

Report at minimum:

- normalized exact match accuracy
- character error rate, CER
- average edit distance
- per-length accuracy
- failure samples

Use normalized comparison:

- remove spaces/hyphens
- uppercase English
- preserve Hangul

Suggested first acceptance target:

```text
normalized_exact_match >= 0.90 on held-out real CCTV crops
CER <= 0.05
```

If the dataset is small or difficult, report realistic metrics and the failure categories instead of hiding weak results.

## Sample Prediction Check

Run prediction on a manually selected folder of real CCTV plate crops:

```text
samples/real_cctv_crops/
```

For each sample, output:

```csv
image_path,ground_truth,prediction,confidence,correct
```

Manually inspect:

- wrong Hangul character
- missing first digits
- missing final four digits
- confusion from glare/reflection
- poor crop quality
- two-line plates
- old/new Korean plate formats

Add repeated failure cases back into training data only after manually correcting labels.

## Export

After selecting the best checkpoint:

```python
output_dir = "artifacts/license_plate_trocr"
processor.save_pretrained(output_dir)
model.save_pretrained(output_dir, safe_serialization=True)
```

Verify the exported folder contains:

```text
config.json
generation_config.json
model.safetensors
processor_config.json
tokenizer.json
tokenizer_config.json
```

Run this smoke test before handoff:

```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

model_dir = "artifacts/license_plate_trocr"
processor = TrOCRProcessor.from_pretrained(model_dir, local_files_only=True)
model = VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True)
print("loaded")
```

## Production Handoff

Copy:

```text
artifacts/license_plate_trocr/
```

to:

```text
AI-CCTV-Factory/weights/license_plate_trocr/
```

Keep the production config:

```yaml
detection:
  license_plate_ocr_backend: trocr
  license_plate_ocr_model_source_dir: weights/license_plate_trocr
```

Then run an app-level smoke test on known cropped plate samples or a short CCTV clip.

## Failure Handling

If output is empty:

- verify tokenizer files are included
- verify `decoder_start_token_id`, `eos_token_id`, and `pad_token_id`
- verify labels are not accidentally blank after normalization
- lower production `license_plate_ocr_confidence_threshold` temporarily for diagnosis

If Hangul is wrong:

- inspect class/token coverage through tokenizer
- add more examples for confused Hangul characters
- check whether labels are corrupted by encoding
- ensure CSV is UTF-8

If digits are dropped:

- add low-resolution digit-heavy failure cases
- check crop padding
- check whether max generation length is long enough

If validation is good but production is bad:

- compare training crops against production detector crops
- collect production crops and label them
- retrain with production-like blur, angle, glare, and crop margins

## Report Format

At completion, report:

```text
OCR training result
- Base model:
- Dataset size:
- Train/val/test split:
- Epochs completed:
- Best checkpoint:
- Normalized exact match:
- CER:
- Average edit distance:

Deployment artifact
- Exported model folder:
- Smoke test result:
- Copied to production path:

Known failure cases
- 

Recommended production config
- license_plate_ocr_backend:
- license_plate_ocr_model_source_dir:
- license_plate_ocr_confidence_threshold:
```

Do not claim the OCR model is ready unless exported loading and real CCTV crop prediction both pass.
