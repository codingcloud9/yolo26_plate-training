#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr_common import DEFAULT_OCR_DIR, load_samples, cer as compute_cer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = REPO_ROOT / "runs" / "ocr"
DEFAULT_NAME = "trocr"
DEFAULT_TRAIN_MANIFEST = DEFAULT_OCR_DIR / "train.jsonl"
DEFAULT_VAL_MANIFEST = DEFAULT_OCR_DIR / "val.jsonl"
BASE_MODEL = "microsoft/trocr-large-printed"
MAX_LABEL_LENGTH = 32


class PlateDataset(Dataset):
    def __init__(self, manifest_path: Path, processor: TrOCRProcessor) -> None:
        self.samples = load_samples(manifest_path)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = Image.open(sample["image_path"]).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        label_ids = self.processor.tokenizer(
            sample["text"],
            padding="max_length",
            max_length=MAX_LABEL_LENGTH,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        # -100은 loss 계산에서 제외 (패딩 토큰)
        label_ids[label_ids == self.processor.tokenizer.pad_token_id] = -100
        return {
            "pixel_values": pixel_values,
            "labels": label_ids,
            "text": sample["text"],
        }


def collate_batch(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
        "texts": [item["text"] for item in batch],
    }


def evaluate(model: VisionEncoderDecoderModel, loader: DataLoader, processor: TrOCRProcessor, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_exact = 0
    total_cer = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            loss = model(pixel_values=pixel_values, labels=labels).loss
            total_loss += float(loss.item())

            generated_ids = model.generate(pixel_values, max_new_tokens=MAX_LABEL_LENGTH)
            preds = processor.batch_decode(generated_ids, skip_special_tokens=True)

            for pred, ref in zip(preds, batch["texts"]):
                pred = pred.strip()
                total_exact += int(pred == ref)
                total_cer += compute_cer(ref, pred)
                total += 1

    n = max(1, total)
    return total_loss / max(1, len(loader)), total_exact / n, total_cer / n


def _fix_sinusoidal_embeddings(model: VisionEncoderDecoderModel, device: torch.device) -> None:
    """TrOCRSinusoidalPositionalEmbedding.weights는 nn.Parameter/buffer가 아닌
    일반 텐서라 .to(device)로 이동되지 않음. 수동으로 올바른 디바이스에 재생성."""
    for module in model.modules():
        if hasattr(module, "weights") and hasattr(module, "get_embedding"):
            module.weights = module.get_embedding(
                module.weights.size(0), module.embedding_dim, module.padding_idx
            ).to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR for license plate OCR.")
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--model", default=BASE_MODEL, help="HuggingFace model ID or local path")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=DEFAULT_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print(f"Loading model: {args.model}")
    processor = TrOCRProcessor.from_pretrained(args.model)
    model = VisionEncoderDecoderModel.from_pretrained(args.model, low_cpu_mem_usage=False)
    _fix_sinusoidal_embeddings(model, device)
    model = model.to(device)

    # TrOCR fine-tuning convention (Microsoft/HuggingFace tutorial):
    # decoder starts with <s> (cls=0), not </s> (eos=2).
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    model.generation_config.eos_token_id = processor.tokenizer.eos_token_id
    model.generation_config.bos_token_id = processor.tokenizer.bos_token_id
    model.generation_config.max_length = MAX_LABEL_LENGTH
    model.generation_config.early_stopping = True
    model.generation_config.num_beams = 4

    train_loader = DataLoader(
        PlateDataset(args.train_manifest.resolve(), processor),
        batch_size=args.batch, shuffle=True, collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        PlateDataset(args.val_manifest.resolve(), processor),
        batch_size=args.batch, shuffle=False, collate_fn=collate_batch,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    run_dir = args.project.resolve() / args.name
    best_dir = run_dir / "best"
    last_dir = run_dir / "last"

    best_exact = float("-inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            loss = model(pixel_values=pixel_values, labels=labels).loss
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        train_loss = running_loss / max(1, len(train_loader))
        val_loss, val_exact, val_cer = evaluate(model, val_loader, processor, device)
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_exact={val_exact:.4f} "
            f"val_cer={val_cer:.4f}"
        )

        model.save_pretrained(str(last_dir))
        processor.save_pretrained(str(last_dir))

        if val_exact > best_exact:
            best_exact = val_exact
            model.save_pretrained(str(best_dir))
            processor.save_pretrained(str(best_dir))
            print(f"  -> best saved (val_exact={val_exact:.4f})")

    print(f"Training complete. Best val_exact: {best_exact:.4f}")
    print(f"Best model: {best_dir}")


if __name__ == "__main__":
    main()
