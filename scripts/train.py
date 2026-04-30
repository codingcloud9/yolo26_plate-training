#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ocr_common import CTCCodec, DEFAULT_CHARSET_PATH, DEFAULT_OCR_DIR, ceil_div, load_samples, read_charset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = REPO_ROOT / "runs" / "ocr"
DEFAULT_NAME = "crnn_ctc"
DEFAULT_TRAIN_MANIFEST = DEFAULT_OCR_DIR / "train.jsonl"
DEFAULT_VAL_MANIFEST = DEFAULT_OCR_DIR / "val.jsonl"
DEFAULT_CHARSET = DEFAULT_CHARSET_PATH
IMAGE_HEIGHT = 32
MAX_IMAGE_WIDTH = 256


@dataclass(slots=True)
class TrainMetadata:
    charset: list[str]
    image_height: int
    max_image_width: int
    encoder_stride: int
    blank_index: int


class OCRDataset(Dataset):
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
        targets = torch.tensor(self.codec.encode(target_text), dtype=torch.long)
        return {
            "image": image_tensor,
            "target": targets,
            "target_length": len(targets),
            "text": target_text,
            "normalized_text": sample["normalized_text"],
            "raw_text": sample["text"],
        }


class CRNN(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.sequence = nn.LSTM(
            input_size=128 * 4,
            hidden_size=128,
            num_layers=2,
            batch_first=False,
            bidirectional=True,
        )
        self.classifier = nn.Linear(256, vocab_size)
        self.encoder_stride = 4

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        batch_size, channels, height, width = features.shape
        if height != 4:
            raise ValueError(f"Unexpected feature height {height}; expected 4")
        sequence = features.permute(3, 0, 1, 2).contiguous().view(width, batch_size, channels * height)
        encoded, _ = self.sequence(sequence)
        return self.classifier(encoded)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a minimal CRNN+CTC OCR model.")
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--charset", type=Path, default=DEFAULT_CHARSET)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def resize_plate_image(image: Image.Image, target_height: int, max_width: int) -> Image.Image:
    scale = target_height / image.height
    new_width = max(1, min(max_width, int(round(image.width * scale))))
    resized = image.resize((new_width, target_height), Image.BILINEAR)
    canvas = Image.new("L", (max_width, target_height), color=255)
    canvas.paste(resized, (0, 0))
    return canvas


def collate_batch(batch: list[dict]) -> dict:
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = torch.cat([item["target"] for item in batch], dim=0)
    target_lengths = torch.tensor([item["target_length"] for item in batch], dtype=torch.long)
    input_length_value = ceil_div(MAX_IMAGE_WIDTH, 4)
    input_lengths = torch.full((len(batch),), input_length_value, dtype=torch.long)
    texts = [item["text"] for item in batch]
    normalized_texts = [item["normalized_text"] for item in batch]
    raw_texts = [item["raw_text"] for item in batch]
    return {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "input_lengths": input_lengths,
        "texts": texts,
        "normalized_texts": normalized_texts,
        "raw_texts": raw_texts,
    }


def make_codec(charset_path: Path, train_manifest: Path, val_manifest: Path) -> CTCCodec:
    if charset_path.exists():
        charset = read_charset(charset_path)
        if charset:
            return CTCCodec(charset)

    fallback_charset: set[str] = set()
    for manifest_path in (train_manifest, val_manifest):
        if manifest_path.exists():
            for sample in load_samples(manifest_path):
                fallback_charset.update(sample["text"])
                fallback_charset.update(sample["normalized_text"])
    if not fallback_charset:
        raise ValueError("No characters found in charset file or manifests.")
    return CTCCodec(sorted(fallback_charset))


def evaluate_model(model: CRNN, loader: DataLoader, codec: CTCCodec, device: torch.device) -> tuple[float, float]:
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    model.eval()
    total_loss = 0.0
    total_exact = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            logits = model(images)
            log_probs = logits.log_softmax(2)
            loss = criterion(log_probs, batch["targets"].to(device), batch["input_lengths"], batch["target_lengths"])
            total_loss += float(loss.item())
            predictions = log_probs.argmax(2).permute(1, 0)
            for prediction, target_text in zip(predictions, batch["texts"]):
                decoded = codec.decode(prediction.tolist())
                total_exact += int(decoded == target_text)
                total += 1
    if total == 0:
        return total_loss, 0.0
    return total_loss / max(1, len(loader)), total_exact / total


def save_checkpoint(path: Path, model: CRNN, metadata: TrainMetadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": asdict(metadata)}, path)


def save_metadata(path: Path, metadata: TrainMetadata, args: argparse.Namespace) -> None:
    payload = {
        "charset": metadata.charset,
        "image_height": metadata.image_height,
        "max_image_width": metadata.max_image_width,
        "encoder_stride": metadata.encoder_stride,
        "blank_index": metadata.blank_index,
        "train_manifest": str(args.train_manifest.resolve()),
        "val_manifest": str(args.val_manifest.resolve()),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    train_manifest = args.train_manifest.resolve()
    val_manifest = args.val_manifest.resolve()
    charset_path = args.charset.resolve()
    if not train_manifest.exists():
        raise FileNotFoundError(f"Train manifest not found: {train_manifest}")

    device = torch.device(args.device)
    codec = make_codec(charset_path, train_manifest, val_manifest)
    train_dataset = OCRDataset(train_manifest, codec)
    if len(train_dataset) == 0:
        raise ValueError("Train manifest is empty.")
    train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_batch)

    val_loader = None
    if val_manifest.exists() and load_samples(val_manifest):
        val_loader = DataLoader(OCRDataset(val_manifest, codec), batch_size=args.batch, shuffle=False, collate_fn=collate_batch)

    model = CRNN(codec.vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    run_dir = args.project.resolve() / args.name
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    metadata_path = run_dir / "metadata.json"
    metadata = TrainMetadata(
        charset=codec.charset,
        image_height=IMAGE_HEIGHT,
        max_image_width=MAX_IMAGE_WIDTH,
        encoder_stride=model.encoder_stride,
        blank_index=0,
    )

    best_metric = float("-inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"]
            input_lengths = batch["input_lengths"]

            optimizer.zero_grad()
            logits = model(images)
            log_probs = logits.log_softmax(2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        train_loss = running_loss / max(1, len(train_loader))
        if val_loader is not None:
            val_loss, val_exact = evaluate_model(model, val_loader, codec, device)
            monitored_metric = val_exact
            print(f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_exact={val_exact:.4f}")
        else:
            monitored_metric = -train_loss
            print(f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} val=skipped")

        save_checkpoint(last_path, model, metadata)
        if monitored_metric > best_metric:
            best_metric = monitored_metric
            save_checkpoint(best_path, model, metadata)

    save_metadata(metadata_path, metadata, args)
    print(f"Saved best checkpoint: {best_path}")
    print(f"Saved last checkpoint: {last_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
