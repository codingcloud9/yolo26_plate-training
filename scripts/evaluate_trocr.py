from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr_common import DEFAULT_TEST_CSV, cer, edit_distance, normalize_text, read_csv_samples


MAX_LABEL_LENGTH = 32


class EvalDataset(Dataset):
    def __init__(self, csv_path: Path, processor: TrOCRProcessor) -> None:
        self.samples = read_csv_samples(csv_path)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        return {
            "pixel_values": pixel_values,
            "image_path": str(sample.image_path),
            "text": normalize_text(sample.text),
        }


def collate_batch(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "image_paths": [item["image_path"] for item in batch],
        "texts": [item["text"] for item in batch],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate exported TrOCR OCR model.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/license_plate_trocr"))
    parser.add_argument("--csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation_predictions.csv"))
    return parser.parse_args()


def load_model(model_dir: Path, device: torch.device) -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    processor = TrOCRProcessor.from_pretrained(model_dir, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True, low_cpu_mem_usage=False)
    model.to(device)
    model.eval()
    return processor, model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    processor, model = load_model(args.model, device)
    dataset = EvalDataset(args.csv, processor)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    rows: list[dict[str, str | bool | float]] = []
    exact = 0
    distance_total = 0
    cer_total = 0.0
    per_length: defaultdict[int, list[int]] = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            generated_ids = model.generate(
                batch["pixel_values"].to(device),
                max_new_tokens=MAX_LABEL_LENGTH,
                num_beams=1,
            )
            preds = [
                normalize_text(text)
                for text in processor.batch_decode(generated_ids, skip_special_tokens=True)
            ]
            for image_path, truth, pred in zip(batch["image_paths"], batch["texts"], preds):
                correct = truth == pred
                exact += int(correct)
                distance = edit_distance(truth, pred)
                distance_total += distance
                cer_total += cer(truth, pred)
                per_length[len(truth)].append(int(correct))
                rows.append(
                    {
                        "image_path": image_path,
                        "ground_truth": truth,
                        "prediction": pred,
                        "correct": correct,
                        "edit_distance": distance,
                    }
                )

    total = max(1, len(rows))
    metrics = {
        "samples": len(rows),
        "normalized_exact_match": exact / total,
        "cer": cer_total / total,
        "average_edit_distance": distance_total / total,
        "per_length_accuracy": {
            str(length): sum(values) / max(1, len(values)) for length, values in sorted(per_length.items())
        },
        "failure_samples": [row for row in rows if not row["correct"]][:25],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "ground_truth", "prediction", "correct", "edit_distance"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"predictions: {args.output}")


if __name__ == "__main__":
    main()
