from __future__ import annotations

import argparse
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from ocr_common import (
    ALLOWED_TEXT_RE,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    OcrSample,
    can_open_image,
    load_raw_samples,
    normalize_text,
    read_csv_samples,
    write_csv_samples,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and validate OCR CSV datasets.")
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--build-from-raw", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--min-width", type=int, default=24)
    parser.add_argument("--min-height", type=int, default=12)
    return parser.parse_args()


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_samples(samples: list[OcrSample], args: argparse.Namespace) -> dict[str, list[OcrSample]]:
    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 0.001:
        raise SystemExit("train/val/test ratios must sum to 1.0")

    deduped: dict[Path, OcrSample] = {}
    for sample in samples:
        deduped.setdefault(sample.image_path.resolve(), sample)

    shuffled = list(deduped.values())
    random.Random(args.seed).shuffle(shuffled)
    total = len(shuffled)
    train_count = int(total * args.train_ratio)
    val_count = int(total * args.val_ratio)
    if total >= 3 and val_count == 0:
        val_count = 1
    if total >= 3 and train_count + val_count >= total:
        val_count = max(1, total - train_count - 1)

    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count : train_count + val_count],
        "test": shuffled[train_count + val_count :],
    }


def build_from_raw(args: argparse.Namespace) -> None:
    samples, stats = load_raw_samples()
    print("Raw scan")
    for key, value in stats.items():
        print(f"- {key}: {value}")
    splits = split_samples(samples, args)
    write_csv_samples(args.train_csv, splits["train"])
    write_csv_samples(args.val_csv, splits["val"])
    write_csv_samples(args.test_csv, splits["test"])
    print("Wrote CSV splits")
    print(f"- train: {len(splits['train'])} -> {args.train_csv}")
    print(f"- val: {len(splits['val'])} -> {args.val_csv}")
    print(f"- test: {len(splits['test'])} -> {args.test_csv}")


def validate_split(name: str, samples: list[OcrSample], args: argparse.Namespace) -> tuple[Counter[str], dict[str, str]]:
    issues: Counter[str] = Counter()
    hashes: dict[str, str] = {}
    seen_paths: set[Path] = set()

    for sample in samples:
        image_path = sample.image_path.resolve()
        text = normalize_text(sample.text)

        if image_path in seen_paths:
            issues["duplicate_image_path"] += 1
            continue
        seen_paths.add(image_path)

        if not image_path.exists():
            issues["missing_image"] += 1
            continue

        ok, size, _ = can_open_image(image_path)
        if not ok or size is None:
            issues["image_open_failed"] += 1
            continue
        width, height = size
        if width < args.min_width or height < args.min_height:
            issues["extremely_small_image"] += 1

        if not text:
            issues["empty_text"] += 1
        elif not ALLOWED_TEXT_RE.match(text):
            issues["invalid_character"] += 1

        hashes[file_sha1(image_path)] = name

    return issues, hashes


def validate_csvs(args: argparse.Namespace) -> bool:
    split_samples_by_name = {
        "train": read_csv_samples(args.train_csv),
        "val": read_csv_samples(args.val_csv),
        "test": read_csv_samples(args.test_csv),
    }

    all_issues: Counter[str] = Counter()
    hash_to_splits: defaultdict[str, set[str]] = defaultdict(set)

    print("Dataset validation")
    for name, samples in split_samples_by_name.items():
        issues, hashes = validate_split(name, samples, args)
        all_issues.update({f"{name}.{key}": value for key, value in issues.items()})
        for digest, split_name in hashes.items():
            hash_to_splits[digest].add(split_name)
        print(f"- {name}: {len(samples)} rows, {sum(issues.values())} issues")
        for key, value in sorted(issues.items()):
            print(f"  - {key}: {value}")

    leaked_hashes = {digest: splits for digest, splits in hash_to_splits.items() if len(splits) > 1}
    if leaked_hashes:
        all_issues["duplicate_or_near_duplicate_across_splits"] += len(leaked_hashes)
        print(f"- duplicate byte-identical crops across splits: {len(leaked_hashes)}")

    if all_issues:
        print("Validation failed")
        for key, value in sorted(all_issues.items()):
            print(f"- {key}: {value}")
        return False

    print("Validation passed")
    return True


def main() -> None:
    args = parse_args()
    if args.build_from_raw:
        build_from_raw(args)
    if not validate_csvs(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
