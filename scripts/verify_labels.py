#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from PIL import UnidentifiedImageError

from ocr_common import DEFAULT_SAMPLES_PATH, charset_counter, image_size, load_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify OCR manifest integrity.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SAMPLES_PATH)
    parser.add_argument("--num-samples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    samples = load_samples(manifest_path)

    issues: Counter[str] = Counter()
    duplicate_images: defaultdict[str, list[str]] = defaultdict(list)
    duplicate_raw: defaultdict[str, list[str]] = defaultdict(list)
    duplicate_normalized: defaultdict[str, list[str]] = defaultdict(list)
    valid_count = 0

    print(f"Loaded {len(samples)} samples from {manifest_path}")
    if not samples:
        print("Manifest is empty.")
        return

    for sample in samples:
        image_path = Path(str(sample.get("image_path", "")))
        text = str(sample.get("text", ""))
        normalized_text = str(sample.get("normalized_text", ""))
        sample_id = str(sample.get("id", ""))

        if not image_path:
            issues["missing_image_path"] += 1
            continue
        if not image_path.exists():
            issues["image_not_found"] += 1
            continue

        try:
            width, height = image_size(image_path)
        except (OSError, UnidentifiedImageError):
            issues["image_open_failed"] += 1
            continue

        if width <= 0 or height <= 0:
            issues["invalid_image_size"] += 1
            continue
        if not text.strip():
            issues["empty_text"] += 1
            continue
        if not normalized_text.strip():
            issues["missing_normalized_text"] += 1
            continue

        duplicate_images[str(image_path)].append(sample_id)
        duplicate_raw[text].append(sample_id)
        duplicate_normalized[normalized_text].append(sample_id)
        valid_count += 1

    repeated_images = {key: ids for key, ids in duplicate_images.items() if len(ids) > 1}
    repeated_raw = {key: ids for key, ids in duplicate_raw.items() if len(ids) > 1}
    repeated_normalized = {key: ids for key, ids in duplicate_normalized.items() if len(ids) > 1}

    charset = charset_counter(samples, field="text")
    normalized_charset = charset_counter(samples, field="normalized_text")

    print("\nIntegrity summary")
    print(f"  valid_samples: {valid_count}")
    print(f"  issues: {sum(issues.values())}")
    for reason, count in sorted(issues.items()):
        print(f"    - {reason}: {count}")
    print(f"  duplicate_image_paths: {len(repeated_images)}")
    print(f"  duplicate_text_values: {len(repeated_raw)}")
    print(f"  duplicate_normalized_values: {len(repeated_normalized)}")

    print("\nCharset summary")
    print(f"  raw_charset_size: {len(charset)}")
    print(f"  normalized_charset_size: {len(normalized_charset)}")
    print(f"  raw_charset: {''.join(sorted(charset))}")
    print(f"  normalized_charset: {''.join(sorted(normalized_charset))}")

    print("\nSample entries")
    for sample in samples[: max(0, args.num_samples)]:
        print(
            f"  - id={sample.get('id')} | image={sample.get('image_path')} | "
            f"text={sample.get('text')} | normalized_text={sample.get('normalized_text')}"
        )

    if repeated_images:
        print("\nRepeated image paths")
        for image_path, ids in list(repeated_images.items())[:5]:
            print(f"  - {image_path}: {ids}")
    if repeated_raw:
        print("\nRepeated raw texts")
        for text, ids in list(repeated_raw.items())[:5]:
            print(f"  - {text}: {ids}")
    if repeated_normalized:
        print("\nRepeated normalized texts")
        for text, ids in list(repeated_normalized.items())[:5]:
            print(f"  - {text}: {ids}")


if __name__ == "__main__":
    main()
