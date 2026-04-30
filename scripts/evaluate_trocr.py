#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr_common import DEFAULT_OCR_DIR, load_samples, cer, normalize_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "ocr" / "trocr" / "best"
DEFAULT_MANIFEST = DEFAULT_OCR_DIR / "test.jsonl"
MAX_LABEL_LENGTH = 32


class EvalDataset(Dataset):
    def __init__(self, manifest_path: Path, processor: TrOCRProcessor) -> None:
        self.samples = load_samples(manifest_path)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = Image.open(sample["image_path"]).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        return {
            "pixel_values": pixel_values,
            "text": sample["text"],
            "normalized_text": sample["normalized_text"],
        }


def collate_batch(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "texts": [item["text"] for item in batch],
        "normalized_texts": [item["normalized_text"] for item in batch],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TrOCR checkpoint or run single-image inference.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="HuggingFace model directory")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _fix_sinusoidal_embeddings(model: VisionEncoderDecoderModel, device: torch.device) -> None:
    """TrOCRSinusoidalPositionalEmbedding.weights는 일반 텐서라 .to()로 이동 안 됨."""
    for module in model.modules():
        if hasattr(module, "weights") and hasattr(module, "get_embedding"):
            module.weights = module.get_embedding(
                module.weights.size(0), module.embedding_dim, module.padding_idx
            ).to(device)


def load_model(weights_path: Path, device: torch.device) -> tuple[VisionEncoderDecoderModel, TrOCRProcessor]:
    processor = TrOCRProcessor.from_pretrained(str(weights_path))
    model = VisionEncoderDecoderModel.from_pretrained(str(weights_path), low_cpu_mem_usage=False)
    _fix_sinusoidal_embeddings(model, device)
    model = model.to(device)
    model.eval()
    return model, processor


def generate_predictions(model: VisionEncoderDecoderModel, processor: TrOCRProcessor, pixel_values: torch.Tensor) -> list[str]:
    with torch.no_grad():
        generated_ids = model.generate(pixel_values, max_new_tokens=MAX_LABEL_LENGTH)
    return [p.strip() for p in processor.batch_decode(generated_ids, skip_special_tokens=True)]


def evaluate_manifest(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    manifest_path: Path,
    batch_size: int,
    device: torch.device,
) -> None:
    dataset = EvalDataset(manifest_path, processor)
    if len(dataset) == 0:
        print(f"Manifest is empty: {manifest_path}")
        return

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    raw_exact = 0
    normalized_exact = 0
    cer_total = 0.0
    total = 0

    for batch in loader:
        preds = generate_predictions(model, processor, batch["pixel_values"].to(device))
        for pred, raw_text, norm_text in zip(preds, batch["texts"], batch["normalized_texts"]):
            raw_exact += int(pred == raw_text)
            normalized_exact += int(normalize_text(pred) == norm_text)
            cer_total += cer(norm_text, normalize_text(pred))
            total += 1

    print(f"Evaluated {total} samples from {manifest_path}")
    print(f"raw_exact_match: {raw_exact / total:.4f}")
    print(f"normalized_exact_match: {normalized_exact / total:.4f}")
    print(f"cer: {cer_total / total:.4f}")


def infer_single_image(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    image_path: Path,
    device: torch.device,
) -> None:
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    pred = generate_predictions(model, processor, pixel_values)[0]
    print(f"image: {image_path.resolve()}")
    print(f"text: {pred}")
    print(f"normalized_text: {normalize_text(pred)}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model, processor = load_model(args.weights.resolve(), device)
    if args.image:
        infer_single_image(model, processor, args.image.resolve(), device)
        return
    evaluate_manifest(model, processor, args.manifest.resolve(), args.batch, device)


if __name__ == "__main__":
    main()
