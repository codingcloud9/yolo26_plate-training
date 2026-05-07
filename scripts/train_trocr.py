from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr_common import (
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    cer,
    edit_distance,
    normalize_text,
    read_csv_samples,
)


MAX_LABEL_LENGTH = 32


class PlateOcrDataset(Dataset):
    def __init__(self, csv_path: Path, processor: TrOCRProcessor) -> None:
        self.samples = read_csv_samples(csv_path)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            normalize_text(sample.text),
            padding="max_length",
            max_length=MAX_LABEL_LENGTH,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels, "text": normalize_text(sample.text)}


def collate_batch(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
        "texts": [item["text"] for item in batch],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR for cropped license plate OCR.")
    parser.add_argument("--base-model", default="weights/license_plate_trocr")
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--project", type=Path, default=Path("runs/trocr"))
    parser.add_argument("--name", default="license_plate_trocr")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/license_plate_trocr"))
    return parser.parse_args()


def fix_sinusoidal_embeddings(model: VisionEncoderDecoderModel, device: torch.device) -> None:
    for module in model.modules():
        if hasattr(module, "weights") and hasattr(module, "get_embedding"):
            module.weights = module.get_embedding(
                module.weights.size(0), module.embedding_dim, module.padding_idx
            ).to(device)


def configure_model(model: VisionEncoderDecoderModel, processor: TrOCRProcessor) -> None:
    tokenizer = processor.tokenizer

    decoder_start_token_id = (
        getattr(model.config, "decoder_start_token_id", None)
        or getattr(model.generation_config, "decoder_start_token_id", None)
        or getattr(model.config.decoder, "decoder_start_token_id", None)
        or tokenizer.cls_token_id
        or tokenizer.bos_token_id
        or tokenizer.eos_token_id
    )
    pad_token_id = (
        getattr(model.config, "pad_token_id", None)
        or getattr(model.generation_config, "pad_token_id", None)
        or getattr(model.config.decoder, "pad_token_id", None)
        or tokenizer.pad_token_id
    )
    eos_token_id = (
        getattr(model.config, "eos_token_id", None)
        or getattr(model.generation_config, "eos_token_id", None)
        or getattr(model.config.decoder, "eos_token_id", None)
        or tokenizer.eos_token_id
    )

    model.config.decoder_start_token_id = decoder_start_token_id
    model.config.pad_token_id = pad_token_id
    model.config.eos_token_id = eos_token_id
    model.generation_config.decoder_start_token_id = decoder_start_token_id
    model.generation_config.pad_token_id = pad_token_id
    model.generation_config.eos_token_id = eos_token_id
    model.config.vocab_size = getattr(model.config.decoder, "vocab_size", len(tokenizer))
    model.generation_config.max_new_tokens = MAX_LABEL_LENGTH
    model.generation_config.num_beams = 1
    model.generation_config.early_stopping = False


def freeze_encoder(model: VisionEncoderDecoderModel) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False


def generate(model: VisionEncoderDecoderModel, processor: TrOCRProcessor, pixel_values: torch.Tensor) -> list[str]:
    generated_ids = model.generate(pixel_values, max_new_tokens=MAX_LABEL_LENGTH, num_beams=1)
    return [normalize_text(text) for text in processor.batch_decode(generated_ids, skip_special_tokens=True)]


def evaluate(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    exact = 0
    total = 0
    distance_total = 0
    cer_total = 0.0
    per_length: defaultdict[int, list[int]] = defaultdict(list)
    failures: list[dict[str, str]] = []

    with torch.no_grad():
        for batch in loader:
            preds = generate(model, processor, batch["pixel_values"].to(device))
            for pred, truth in zip(preds, batch["texts"]):
                is_correct = pred == truth
                exact += int(is_correct)
                total += 1
                distance = edit_distance(truth, pred)
                distance_total += distance
                cer_total += cer(truth, pred)
                per_length[len(truth)].append(int(is_correct))
                if not is_correct and len(failures) < 25:
                    failures.append({"ground_truth": truth, "prediction": pred})

    total = max(1, total)
    return {
        "normalized_exact_match": exact / total,
        "cer": cer_total / total,
        "average_edit_distance": distance_total / total,
        "per_length_accuracy": {
            str(length): sum(values) / max(1, len(values)) for length, values in sorted(per_length.items())
        },
        "failure_samples": failures,
    }


def save_export(model: VisionEncoderDecoderModel, processor: TrOCRProcessor, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(output_dir)
    model.save_pretrained(output_dir, safe_serialization=True)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    use_fp16 = args.fp16 and device.type == "cuda"

    processor = TrOCRProcessor.from_pretrained(args.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(args.base_model, low_cpu_mem_usage=False)
    configure_model(model, processor)
    if args.freeze_encoder:
        freeze_encoder(model)
    model.to(device)
    fix_sinusoidal_embeddings(model, device)

    train_loader = DataLoader(
        PlateOcrDataset(args.train_csv, processor),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        PlateOcrDataset(args.val_csv, processor),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    run_dir = args.project / args.name
    best_dir = run_dir / "best"
    last_dir = run_dir / "last"
    best_exact = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(progress, start=1):
            with torch.cuda.amp.autocast(enabled=use_fp16):
                loss = model(
                    pixel_values=batch["pixel_values"].to(device),
                    labels=batch["labels"].to(device),
                ).loss
                scaled_loss = loss / args.gradient_accumulation_steps
            scaler.scale(scaled_loss).backward()
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item())
            steps += 1
            progress.set_postfix(loss=total_loss / max(1, steps))

        metrics = evaluate(model, processor, val_loader, device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = total_loss / max(1, steps)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))

        save_export(model, processor, last_dir)
        if metrics["normalized_exact_match"] > best_exact:
            best_exact = metrics["normalized_exact_match"]
            save_export(model, processor, best_dir)
            if args.artifact_dir.exists():
                shutil.rmtree(args.artifact_dir)
            shutil.copytree(best_dir, args.artifact_dir)
            print(f"best exported to {args.artifact_dir}")

    print(f"Training complete. Best normalized_exact_match={best_exact:.4f}")


if __name__ == "__main__":
    main()
