#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_IMAGE_DIR = REPO_ROOT / "data" / "raw" / "images"
DEFAULT_RAW_LABEL_DIR = REPO_ROOT / "data" / "raw" / "labels"
DEFAULT_OCR_DIR = REPO_ROOT / "data" / "ocr"
DEFAULT_SAMPLES_PATH = DEFAULT_OCR_DIR / "samples.jsonl"
DEFAULT_CHARSET_PATH = DEFAULT_OCR_DIR / "charset.txt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BLANK_INDEX = 0


@dataclass(slots=True)
class SampleEntry:
    image_path: str
    text: str
    normalized_text: str
    id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "image_path": self.image_path,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "id": self.id,
        }


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).strip()
    normalized = normalized.replace(" ", "").replace("-", "")
    return "".join(char.upper() if char.isascii() and char.isalpha() else char for char in normalized)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_image_index(image_dir: Path) -> dict[str, Path]:
    return {
        path.name: path
        for path in sorted(image_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_samples(path: Path) -> list[dict]:
    samples: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            samples.append(row)
    return samples


def write_charset(path: Path, texts: Iterable[str]) -> list[str]:
    charset = sorted({char for text in texts for char in text})
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(charset))
        if charset:
            handle.write("\n")
    return charset


def read_charset(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle if line.rstrip("\n")]


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def charset_counter(samples: Iterable[dict], field: str = "text") -> Counter[str]:
    counter: Counter[str] = Counter()
    for sample in samples:
        counter.update(str(sample.get(field, "")))
    return counter


class CTCCodec:
    def __init__(self, charset: Iterable[str]) -> None:
        unique_charset = list(dict.fromkeys(charset))
        self.charset = unique_charset
        self.char_to_index = {char: index + 1 for index, char in enumerate(unique_charset)}
        self.index_to_char = {index + 1: char for index, char in enumerate(unique_charset)}

    @property
    def vocab_size(self) -> int:
        return len(self.charset) + 1

    def encode(self, text: str) -> list[int]:
        missing = [char for char in text if char not in self.char_to_index]
        if missing:
            missing_display = "".join(dict.fromkeys(missing))
            raise ValueError(f"Text contains chars outside charset: {missing_display}")
        return [self.char_to_index[char] for char in text]

    def decode(self, indices: Iterable[int]) -> str:
        decoded: list[str] = []
        previous = None
        for index in indices:
            index = int(index)
            if index != BLANK_INDEX and index != previous:
                decoded.append(self.index_to_char.get(index, ""))
            previous = index
        return "".join(decoded)


def cer(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution_cost = 0 if ref_char == hyp_char else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1] / max(1, len(reference))


def ceil_div(value: int, divisor: int) -> int:
    return int(math.ceil(value / divisor))
