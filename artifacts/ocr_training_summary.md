# OCR Training Summary

## OCR training result

- Base model: `weights/license_plate_trocr`
- Dataset size: 76,412 matched cropped plate images
- Train/val/test split: 61,129 / 11,461 / 3,822
- Epochs completed: pending
- Best checkpoint: pending
- Normalized exact match: pending
- CER: pending
- Average edit distance: pending

## Deployment artifact

- Exported model folder: pending `artifacts/license_plate_trocr`
- Smoke test result: pending
- Copied to production path: pending

## Known failure cases

- pending real CCTV crop prediction review

## Recommended production config

- `license_plate_ocr_backend: trocr`
- `license_plate_ocr_model_source_dir: weights/license_plate_trocr`
- `license_plate_ocr_confidence_threshold: tune after sample prediction review`

Do not mark the OCR model ready until exported loading and real CCTV crop
prediction checks both pass.
