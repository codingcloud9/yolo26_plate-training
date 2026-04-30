#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ocr_common import (
    DEFAULT_CHARSET_PATH,
    DEFAULT_RAW_IMAGE_DIR,
    DEFAULT_RAW_LABEL_DIR,
    DEFAULT_SAMPLES_PATH,
    SampleEntry,
    build_image_index,
    load_json,
    normalize_text,
    write_charset,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw OCR JSON labels into an OCR manifest.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_RAW_IMAGE_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_RAW_LABEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_SAMPLES_PATH)
    parser.add_argument("--charset-output", type=Path, default=DEFAULT_CHARSET_PATH)
    return parser.parse_args()


def build_sample(label_path: Path, image_index: dict[str, Path]) -> tuple[SampleEntry | None, str | None]:
    data = load_json(label_path)
    image_name = Path(str(data.get("imagePath", "")).strip()).name
    if not image_name:
        return None, "missing_image_path"

    image_path = image_index.get(image_name)
    if image_path is None:
        return None, "image_not_found"

    raw_text = str(data.get("value", ""))
    text = raw_text.strip()
    if not text:
        return None, "empty_text"

    normalized_text = normalize_text(raw_text)
    if not normalized_text:
        return None, "empty_normalized_text"

    sample_id = str(data.get("id", label_path.stem)).strip() or label_path.stem
    return (
        SampleEntry(
            image_path=str(image_path.resolve().as_posix()),
            text=text,
            normalized_text=normalized_text,
            id=sample_id,
        ),
        None,
    )


def main() -> None:
    args = parse_args()
    image_dir = args.image_dir.resolve()
    label_dir = args.label_dir.resolve()
    output_path = args.output.resolve()
    charset_output = args.charset_output.resolve()

    image_index = build_image_index(image_dir)
    label_files = sorted(label_dir.glob("*.json"))
    skip_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    samples: list[SampleEntry] = []

    print(f"Scanning labels from {label_dir}")
    print(f"Scanning images from {image_dir}")
    print(f"Found {len(label_files)} label files and {len(image_index)} candidate images")

    for label_path in label_files:
        try:
            sample, skip_reason = build_sample(label_path, image_index)
            if sample is not None:
                samples.append(sample)
            else:
                skip_counts[skip_reason or "unknown_skip"] += 1
        except Exception as exc:  # pragma: no cover - defensive summary for malformed external data
            error_counts[type(exc).__name__] += 1
            print(f"Error: {label_path} -> {exc}")

    rows = [sample.to_dict() for sample in samples]
    write_jsonl(output_path, rows)
    charset = write_charset(charset_output, (sample.text for sample in samples))

    print("\nConversion summary")
    print(f"  success: {len(samples)}")
    print(f"  skipped: {sum(skip_counts.values())}")
    for reason, count in sorted(skip_counts.items()):
        print(f"    - {reason}: {count}")
    print(f"  errors: {sum(error_counts.values())}")
    for reason, count in sorted(error_counts.items()):
        print(f"    - {reason}: {count}")
    print(f"  manifest: {output_path}")
    print(f"  charset: {charset_output} ({len(charset)} chars)")


if __name__ == "__main__":
    main()
