#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

from ocr_common import DEFAULT_OCR_DIR, DEFAULT_SAMPLES_PATH, load_samples, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split OCR samples.jsonl into train/val/test manifests.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SAMPLES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OCR_DIR)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def allocate_split_counts(total: int, train_ratio: float, val_ratio: float) -> dict[str, int]:
    if total <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if total == 1:
        return {"train": 1, "val": 0, "test": 0}
    if total == 2:
        return {"train": 1, "val": 0, "test": 1}

    train_count = max(1, int(round(total * train_ratio)))
    val_count = int(round(total * val_ratio))
    test_count = total - train_count - val_count

    if test_count < 0:
        overflow = -test_count
        reduce_val = min(val_count, overflow)
        val_count -= reduce_val
        overflow -= reduce_val
        train_count = max(1, train_count - overflow)
        test_count = total - train_count - val_count

    if test_count == 0 and total >= 3:
        if train_count > 1:
            train_count -= 1
            test_count += 1
        elif val_count > 0:
            val_count -= 1
            test_count += 1

    return {"train": train_count, "val": val_count, "test": test_count}


def main() -> None:
    args = parse_args()
    if args.train_ratio <= 0 or args.val_ratio < 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio must be > 0, val_ratio must be >= 0, and their sum must be < 1")

    samples = load_samples(args.manifest.resolve())
    if not samples:
        print("No OCR samples found to split.")
        return

    random.Random(args.seed).shuffle(samples)
    counts = allocate_split_counts(len(samples), args.train_ratio, args.val_ratio)
    train_end = counts["train"]
    val_end = train_end + counts["val"]
    splits = {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:],
    }

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        output_path = output_dir / f"{split_name}.jsonl"
        write_jsonl(output_path, rows)
        print(f"{split_name}: {len(rows)} -> {output_path}")

    print(f"\nSplit {len(samples)} OCR samples deterministically with seed={args.seed}")


if __name__ == "__main__":
    main()
