from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_IMAGE_DIR = REPO_ROOT / "data" / "raw" / "images"
RAW_LABEL_DIR = REPO_ROOT / "data" / "raw" / "labels"
DATA_DIR = REPO_ROOT / "data"
DEFAULT_TRAIN_CSV = DATA_DIR / "train.csv"
DEFAULT_VAL_CSV = DATA_DIR / "val.csv"
DEFAULT_TEST_CSV = DATA_DIR / "test.csv"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
ALLOWED_TEXT_RE = re.compile(r"^[0-9A-Z가-힣ㄱ-ㅎㅏ-ㅣ]+$")


@dataclass(frozen=True)
class OcrSample:
    image_path: Path
    text: str
    sample_id: str = ""


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", str(text)).strip()
    for token in (" ", "-", "."):
        normalized = normalized.replace(token, "")
    return "".join(char.upper() if char.isascii() and char.isalpha() else char for char in normalized)


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (REPO_ROOT / candidate).resolve()


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def image_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_csv_samples(path: Path) -> list[OcrSample]:
    samples: list[OcrSample] = []
    if not path.exists():
        return samples
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "image_path" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError(f"{path} must contain image_path,text columns")
        for row_number, row in enumerate(reader, start=2):
            image_path = str(row.get("image_path", "")).strip()
            text = normalize_text(str(row.get("text", "")))
            if not image_path and not text:
                continue
            samples.append(OcrSample(resolve_project_path(image_path), text, str(row_number)))
    return samples


def write_csv_samples(path: Path, samples: Iterable[OcrSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "text"])
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "image_path": project_relative(sample.image_path),
                    "text": normalize_text(sample.text),
                }
            )


def load_raw_samples(image_dir: Path = RAW_IMAGE_DIR, label_dir: Path = RAW_LABEL_DIR) -> tuple[list[OcrSample], dict[str, int]]:
    images = {path.name: path for path in image_files(image_dir)}
    samples: list[OcrSample] = []
    stats = {
        "labels": 0,
        "images": len(images),
        "missing_image": 0,
        "empty_text": 0,
        "invalid_json": 0,
    }

    for label_path in sorted(label_dir.glob("*.json")):
        stats["labels"] += 1
        try:
            data = json.loads(label_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            stats["invalid_json"] += 1
            continue

        image_name = Path(str(data.get("imagePath", "")).strip()).name
        image_path = images.get(image_name)
        if image_path is None:
            stats["missing_image"] += 1
            continue

        text = normalize_text(str(data.get("value", "")))
        if not text:
            stats["empty_text"] += 1
            continue

        samples.append(OcrSample(image_path.resolve(), text, str(data.get("id", label_path.stem))))

    return samples, stats


def can_open_image(path: Path) -> tuple[bool, tuple[int, int] | None, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return True, image.size, None
    except Exception as exc:  # external data audit should report and continue
        return False, None, str(exc)


def edit_distance(reference: str, hypothesis: str) -> int:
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
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / max(1, len(reference))
