"""Load labeled NEXUS examples and encode their available modalities."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from backend.app.core.config import BASE_DIR
from preprocessing.audio_processor import MAX_AUDIO_BYTES, preprocess_audio
from preprocessing.image_processor import MAX_IMAGE_BYTES, preprocess_image
from preprocessing.text_processor import preprocess_text
from preprocessing.video_processor import MAX_VIDEO_BYTES, preprocess_video

LABEL_TO_INDEX = {"credible": 0, "needs_review": 1}
ALLOWED_DATASET_SUFFIXES = {".csv", ".json", ".jsonl"}
ALLOWED_MEDIA_SUFFIXES = {
    "image": {".jpg", ".jpeg", ".png"},
    "audio": {".wav", ".mp3", ".m4a"},
    "video": {".mp4", ".mov", ".avi"},
}
MAX_DATASET_ROWS = 100_000
MAX_RECORD_TEXT_LENGTH = 20_000


@dataclass
class LabeledExample:
    embeddings: dict[str, torch.Tensor]
    quality: dict[str, torch.Tensor]
    label: int


def _read_rows(dataset_path: Path) -> list[dict[str, Any]]:
    try:
        if dataset_path.suffix.lower() == ".csv":
            with dataset_path.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
        elif dataset_path.suffix.lower() == ".jsonl":
            with dataset_path.open("r", encoding="utf-8-sig") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
        else:
            with dataset_path.open("r", encoding="utf-8-sig") as stream:
                document = json.load(stream)
            if isinstance(document, list):
                rows = document
            elif isinstance(document, dict):
                rows = document.get("data")
            else:
                raise ValueError("JSON datasets must be an array or an object with a 'data' array.")
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error) as exc:
        raise ValueError(f"Could not read dataset file: {exc}") from exc

    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset must contain a non-empty list of labeled records.")
    if len(rows) > MAX_DATASET_ROWS:
        raise ValueError(f"Dataset exceeds the {MAX_DATASET_ROWS:,} row limit.")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Every dataset row must be a JSON object or CSV record.")
    return rows


def _resolve_media(raw_root: Path, dataset_path: Path, value: Any, modality: str) -> Path | None:
    if value is None or not str(value).strip():
        return None
    relative_path = Path(str(value).strip())
    if relative_path.is_absolute():
        raise ValueError(f"{modality} paths must be relative to datasets/raw.")
    resolved = (dataset_path.parent / relative_path).resolve()
    if not resolved.is_relative_to(raw_root):
        raise ValueError(f"{modality} path must stay inside datasets/raw.")
    if resolved.suffix.lower() not in ALLOWED_MEDIA_SUFFIXES[modality]:
        raise ValueError(f"Unsupported {modality} file extension: {resolved.suffix or '(none)'}.")
    if not resolved.is_file():
        raise ValueError(f"Dataset references a missing {modality} file: {relative_path}.")
    return resolved


def _encode_record(
    row: dict[str, Any], dataset_path: Path, raw_root: Path, row_number: int, model=None
) -> LabeledExample:
    label = str(row.get("label", "")).strip().lower()
    if label not in LABEL_TO_INDEX:
        raise ValueError(
            f"Row {row_number} has unsupported label {label!r}; use 'credible' or 'needs_review'."
        )

    embeddings: dict[str, torch.Tensor] = {}
    quality: dict[str, torch.Tensor] = {}
    text = str(row.get("text", "") or "").strip()
    if len(text) > MAX_RECORD_TEXT_LENGTH:
        raise ValueError(f"Text in row {row_number} exceeds {MAX_RECORD_TEXT_LENGTH:,} characters.")
    if text:
        processed = preprocess_text(text, encoder=model.text_encoder if model else None)
        embeddings["text"] = processed["embedding"].detach().cpu()
        quality["text"] = processed["quality"].detach().cpu()

    for modality in ("image", "audio", "video"):
        media_path = _resolve_media(raw_root, dataset_path, row.get(modality), modality)
        if media_path is None:
            continue
        encoder = getattr(model, f"{modality}_encoder", None) if model else None
        processed = modality_preprocessors[modality](media_path, encoder=encoder)
        embeddings[modality] = processed["embedding"].detach().cpu()
        quality[modality] = processed["quality"].detach().cpu()

    if not embeddings:
        raise ValueError(f"Row {row_number} has no text or valid media path.")
    return LabeledExample(embeddings=embeddings, quality=quality, label=LABEL_TO_INDEX[label])


def _preprocess_media(path: Path, encoder=None) -> dict:
    modality = next(
        name for name, extensions in ALLOWED_MEDIA_SUFFIXES.items()
        if path.suffix.lower() in extensions
    )
    max_bytes = {
        "image": MAX_IMAGE_BYTES,
        "audio": MAX_AUDIO_BYTES,
        "video": MAX_VIDEO_BYTES,
    }[modality]
    if path.stat().st_size > max_bytes:
        raise ValueError(f"{modality.capitalize()} file exceeds the {max_bytes // (1024 * 1024)} MB preprocessing limit.")
    raw_bytes = path.read_bytes()
    if path.suffix.lower() in ALLOWED_MEDIA_SUFFIXES["image"]:
        return preprocess_image(raw_bytes, encoder=encoder)
    if path.suffix.lower() in ALLOWED_MEDIA_SUFFIXES["audio"]:
        return preprocess_audio(raw_bytes, encoder=encoder)
    return preprocess_video(raw_bytes, filename=path.name, encoder=encoder)


modality_preprocessors = {
    "image": _preprocess_media,
    "audio": _preprocess_media,
    "video": _preprocess_media,
}


def load_labeled_dataset(filename: str, model=None) -> tuple[list[LabeledExample], dict[str, Any]]:
    """Load a labeled CSV/JSON/JSONL file inside datasets/raw and encode it."""
    raw_root = (BASE_DIR / "datasets" / "raw").resolve()
    supplied = Path(filename)
    if supplied.is_absolute():
        dataset_path = supplied.resolve()
    elif filename.replace("\\", "/").startswith("datasets/raw/"):
        dataset_path = (BASE_DIR / supplied).resolve()
    else:
        dataset_path = (raw_root / supplied).resolve()
    if not dataset_path.is_relative_to(raw_root):
        raise ValueError("Dataset file must be inside datasets/raw.")
    if dataset_path.suffix.lower() not in ALLOWED_DATASET_SUFFIXES:
        raise ValueError("Real training accepts CSV, JSON, or JSONL files.")
    if not dataset_path.is_file():
        raise ValueError(f"Dataset file not found in datasets/raw: {filename}")

    rows = _read_rows(dataset_path)
    examples = [
        _encode_record(row, dataset_path, raw_root, index, model)
        for index, row in enumerate(rows, start=2)
    ]
    class_counts = {
        label: sum(example.label == index for example in examples)
        for label, index in LABEL_TO_INDEX.items()
    }
    if any(count < 10 for count in class_counts.values()):
        raise ValueError(
            "Labeled training requires at least 10 records per class "
            "(credible and needs_review) for a meaningful held-out validation split."
        )
    modality_counts = {
        modality: sum(modality in example.embeddings for example in examples)
        for modality in ("image", "text", "audio", "video")
    }
    return examples, {
        "filename": dataset_path.name,
        "samples": len(examples),
        "class_counts": class_counts,
        "modality_counts": modality_counts,
    }
