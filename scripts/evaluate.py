#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ocr_common import CTCCodec, DEFAULT_OCR_DIR, cer, load_samples, normalize_text
from train import CRNN, MAX_IMAGE_WIDTH, IMAGE_HEIGHT, collate_batch, resize_plate_image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "ocr" / "crnn_ctc" / "best.pt"
DEFAULT_MANIFEST = DEFAULT_OCR_DIR / "test.jsonl"


class EvalDataset(Dataset):
    def __init__(self, manifest_path: Path, codec: CTCCodec) -> None:
        self.samples = load_samples(manifest_path)
        self.codec = codec

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = Image.open(sample["image_path"]).convert("L")
        image = resize_plate_image(image, IMAGE_HEIGHT, MAX_IMAGE_WIDTH)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).unsqueeze(0)
        target_text = sample["text"]
        target = torch.tensor(self.codec.encode(target_text), dtype=torch.long)
        return {
            "image": image_tensor,
            "target": target,
            "target_length": len(target),
            "text": target_text,
            "normalized_text": sample["normalized_text"],
            "raw_text": sample["text"],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained OCR checkpoint or run single-image inference.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_checkpoint(weights_path: Path, device: torch.device) -> tuple[CRNN, CTCCodec]:
    checkpoint = torch.load(weights_path, map_location=device)
    metadata = checkpoint.get("metadata")
    if not metadata:
        metadata_path = weights_path.with_name("metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    codec = CTCCodec(metadata["charset"])
    model = CRNN(codec.vocab_size).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, codec


def decode_logits(model: CRNN, codec: CTCCodec, images: torch.Tensor) -> list[str]:
    with torch.no_grad():
        log_probs = model(images).log_softmax(2)
        predictions = log_probs.argmax(2).permute(1, 0)
    return [codec.decode(prediction.tolist()) for prediction in predictions]


def evaluate_manifest(model: CRNN, codec: CTCCodec, manifest_path: Path, batch_size: int, device: torch.device) -> None:
    dataset = EvalDataset(manifest_path, codec)
    if len(dataset) == 0:
        print(f"Manifest is empty: {manifest_path}")
        return

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    raw_exact = 0
    normalized_exact = 0
    cer_total = 0.0
    total = 0

    for batch in loader:
        predictions = decode_logits(model, codec, batch["images"].to(device))
        for prediction, raw_text, normalized_text in zip(predictions, batch["texts"], batch["normalized_texts"]):
            raw_exact += int(prediction == raw_text)
            normalized_exact += int(normalize_text(prediction) == normalized_text)
            cer_total += cer(normalized_text, normalize_text(prediction))
            total += 1

    print(f"Evaluated {total} samples from {manifest_path}")
    print(f"raw_exact_match: {raw_exact / total:.4f}")
    print(f"normalized_exact_match: {normalized_exact / total:.4f}")
    print(f"cer: {cer_total / total:.4f}")


def infer_single_image(model: CRNN, codec: CTCCodec, image_path: Path, device: torch.device) -> None:
    image = Image.open(image_path).convert("L")
    tensor_image = resize_plate_image(image, IMAGE_HEIGHT, MAX_IMAGE_WIDTH)
    image_array = np.asarray(tensor_image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)
    prediction = decode_logits(model, codec, image_tensor.to(device))[0]
    print(f"image: {image_path.resolve()}")
    print(f"text: {prediction}")
    print(f"normalized_text: {normalize_text(prediction)}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model, codec = load_checkpoint(args.weights.resolve(), device)
    if args.image:
        infer_single_image(model, codec, args.image.resolve(), device)
        return
    evaluate_manifest(model, codec, args.manifest.resolve(), args.batch, device)


if __name__ == "__main__":
    main()
