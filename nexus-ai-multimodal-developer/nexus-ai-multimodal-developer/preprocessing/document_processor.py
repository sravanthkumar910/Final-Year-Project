"""
NEXUS AI Document/Dataset Processor
=====================================
Handles .csv, .json, .jsonl, .txt, .pdf file uploads.
Extracts text content, row count (CSV), entities, summary, and returns a
text-compatible embedding so the Document modality can join the pipeline.
"""
import io
import json
import logging
import re
from pathlib import Path

import torch

logger = logging.getLogger("nexus.preprocessing.document")


# ── text encoder is reused for documents (they are fundamentally text) ──────
def _get_text_encoder():
    _enc = getattr(_get_text_encoder, "_enc", None)
    if _enc is None:
        from ml.encoders.text_encoder import TextEncoder
        _enc = TextEncoder()
        _enc.eval()
        _get_text_encoder._enc = _enc
    return _enc


def _quality_tensor(score: float) -> torch.Tensor:
    s = max(0.0, min(1.0, score))
    return torch.tensor([[s, 1.0 - s, s * 0.9, 0.95]], dtype=torch.float32)


def _extract_csv(raw: bytes) -> dict:
    import csv
    text_buf = raw.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text_buf))
    rows = []
    try:
        rows = list(reader)
    except Exception:
        pass
    columns = reader.fieldnames or []
    num_rows = len(rows)
    preview_lines = []
    for row in rows[:5]:
        preview_lines.append(", ".join(f"{k}: {v}" for k, v in row.items()))
    preview_text = "; ".join(preview_lines) if preview_lines else text_buf[:800]
    return {
        "format": "csv",
        "num_rows": num_rows,
        "num_columns": len(columns),
        "columns": list(columns),
        "preview_text": preview_text,
        "full_text": preview_text,
        "char_count": len(text_buf),
    }


def _extract_json(raw: bytes) -> dict:
    text = raw.decode("utf-8", errors="replace")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, list):
        num_records = len(obj)
        sample = json.dumps(obj[:3], indent=2, ensure_ascii=False)[:1200]
    elif isinstance(obj, dict):
        num_records = 1
        sample = json.dumps(obj, indent=2, ensure_ascii=False)[:1200]
    else:
        num_records = 0
        sample = text[:1200]
    return {
        "format": "json",
        "num_records": num_records,
        "preview_text": sample,
        "full_text": sample,
        "char_count": len(text),
    }


def _extract_jsonl(raw: bytes) -> dict:
    text = raw.decode("utf-8", errors="replace")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    parsed = []
    for line in lines[:5]:
        try:
            parsed.append(json.loads(line))
        except Exception:
            parsed.append(line)
    preview = json.dumps(parsed, indent=2, ensure_ascii=False)[:1200]
    return {
        "format": "jsonl",
        "num_records": len(lines),
        "preview_text": preview,
        "full_text": preview,
        "char_count": len(text),
    }


def _extract_txt(raw: bytes) -> dict:
    text = raw.decode("utf-8", errors="replace")
    return {
        "format": "txt",
        "num_rows": text.count("\n"),
        "preview_text": text[:1200],
        "full_text": text[:4000],
        "char_count": len(text),
    }


def _extract_pdf(raw: bytes) -> dict:
    text = ""
    num_pages = 0
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        num_pages = len(reader.pages)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=raw, filetype="pdf")
            num_pages = len(doc)
            for page in doc:
                text += page.get_text()
            doc.close()
        except Exception:
            try:
                from pdfminer.high_level import extract_text as pdfminer_extract
                text = pdfminer_extract(io.BytesIO(raw))
            except Exception:
                text = raw.decode("latin-1", errors="replace")[:4000]
    text = text.strip()
    return {
        "format": "pdf",
        "num_pages": num_pages,
        "preview_text": text[:1200],
        "full_text": text[:4000],
        "char_count": len(text),
    }


def _keyword_extract(text: str) -> list:
    words = re.findall(r"[A-Za-z][a-z]{2,}", text)
    freq: dict = {}
    for w in words:
        freq[w.lower()] = freq.get(w.lower(), 0) + 1
    stop = {
        "the", "and", "for", "are", "but", "not", "that", "this", "with",
        "from", "was", "has", "had", "have", "its", "our", "can", "you",
        "all", "also", "been", "they", "were", "more", "will", "their",
        "than", "about", "into", "one", "each", "which", "would", "could",
        "should", "some", "any", "over", "out", "use", "used", "when",
        "then", "data", "value", "values",
    }
    keywords = sorted(
        [w for w, c in freq.items() if c >= 2 and w not in stop],
        key=lambda w: -freq[w]
    )[:12]
    return keywords


def preprocess_document(raw: bytes, filename: str = "document.txt") -> dict:
    """
    Process a document file (csv/json/jsonl/txt/pdf) and return a dict with:
      - embedding (torch.Tensor 1 x embed_dim)
      - quality   (torch.Tensor 1 x 4)
      - format, preview_text, full_text, char_count
      - keywords, num_rows/num_records/num_pages (format-dependent)
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".csv":
        info = _extract_csv(raw)
    elif suffix == ".json":
        info = _extract_json(raw)
    elif suffix == ".jsonl":
        info = _extract_jsonl(raw)
    elif suffix == ".pdf":
        info = _extract_pdf(raw)
    else:
        info = _extract_txt(raw)

    full_text = info.get("full_text", "") or ""
    preview_text = info.get("preview_text", "") or ""
    char_count = info.get("char_count", len(full_text))

    encode_text = (full_text or preview_text)[:2000].strip() or f"Document: {filename}"
    try:
        encoder = _get_text_encoder()
        with torch.no_grad():
            embedding = encoder([encode_text]).detach().cpu()
    except Exception as exc:
        logger.warning("Document encoding failed: %s — using zero vector", exc)
        from ml.encoders.text_encoder import TEXT_EMBED_DIM_FALLBACK
        embedding = torch.zeros(1, TEXT_EMBED_DIM_FALLBACK)

    score = min(1.0, char_count / 2000.0) * 0.7 + 0.3
    quality = _quality_tensor(score)
    keywords = _keyword_extract(full_text or preview_text)

    result = {
        "embedding": embedding,
        "quality": quality,
        "format": info.get("format", "txt"),
        "filename": filename,
        "char_count": char_count,
        "preview_text": preview_text,
        "full_text": full_text,
        "keywords": keywords,
        "document_quality_score": round(score, 3),
    }

    for key in ("num_rows", "num_columns", "columns", "num_records", "num_pages"):
        if key in info:
            result[key] = info[key]

    return result

