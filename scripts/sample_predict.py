from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr_common import image_files, normalize_text, read_csv_samples


MAX_LABEL_LENGTH = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict OCR text for real CCTV crop samples.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/license_plate_trocr"))
    parser.add_argument("--source", type=Path, help="Folder or image path for unlabeled cropped plates.")
    parser.add_argument("--csv", type=Path, help="Optional labeled CSV with image_path,text columns.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/sample_predictions.csv"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_inputs(args: argparse.Namespace) -> list[tuple[Path, str]]:
    if args.csv:
        return [(sample.image_path, normalize_text(sample.text)) for sample in read_csv_samples(args.csv)]
    if not args.source:
        raise SystemExit("Provide --source or --csv")
    if args.source.is_file():
        return [(args.source, "")]
    return [(path, "") for path in image_files(args.source)]


def prediction_confidence(outputs) -> float:
    if not getattr(outputs, "scores", None):
        return 0.0
    confidences = []
    for scores in outputs.scores:
        probabilities = scores.softmax(dim=-1)
        confidences.append(float(probabilities.max(dim=-1).values.mean().item()))
    return sum(confidences) / max(1, len(confidences))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    processor = TrOCRProcessor.from_pretrained(args.model, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(args.model, local_files_only=True, low_cpu_mem_usage=False)
    model.to(device)
    model.eval()

    rows = []
    with torch.no_grad():
        for image_path, truth in load_inputs(args):
            image = Image.open(image_path).convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
            outputs = model.generate(
                pixel_values,
                max_new_tokens=MAX_LABEL_LENGTH,
                num_beams=1,
                output_scores=True,
                return_dict_in_generate=True,
            )
            prediction = normalize_text(processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0])
            rows.append(
                {
                    "image_path": str(image_path),
                    "ground_truth": truth,
                    "prediction": prediction,
                    "confidence": f"{prediction_confidence(outputs):.6f}",
                    "correct": "" if not truth else str(prediction == truth),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "ground_truth", "prediction", "confidence", "correct"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
