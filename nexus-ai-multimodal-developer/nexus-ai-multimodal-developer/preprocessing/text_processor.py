"""
Text Preprocessing Pipeline — Upgraded
========================================
Accepts typed text, OCR-sourced, or Whisper-sourced text.
Applies:
  1. Rule-based spelling correction (always available)
  2. LLM-powered intelligent correction (when API configured)
  3. Semantic keyword and entity extraction
  4. Quality scoring
"""
import re
from typing import Optional

from ml.encoders.text_encoder import TextEncoder
from preprocessing.quality_processor import text_quality

MAX_TEXT_CHARS = 20_000

# Extended correction dictionary covering common mistakes
_CORRECTIONS: dict[str, str] = {
    "bat's man": "batsman",
    "bats man": "batsman",
    "maked liked a": "performed as",
    "maked like a": "performed as",
    "corerct": "correct",
    "ruinning": "running",
    "speching": "speaking",
    "speelling": "spelling",
    "helicoper": "helicopter",
    "definitaly": "definitely",
    "definately": "definitely",
    "recieve": "receive",
    "acheive": "achieve",
    "occured": "occurred",
    "seprate": "separate",
    "teh ": "the ",
    "thier": "their",
    "becuase": "because",
    "upadte": "update",
    "inlcuded": "included",
    "realbel": "reliable",
    "realble": "reliable",
    "proficinla": "professional",
    "advnaced": "advanced",
    "impelmented": "implemented",
    "workign": "working",
    "fomrate": "format",
    "cobined": "combined",
    "bluerness": "blurriness",
    "corerct;kyo": "corrections",
    "speelling mistakes": "spelling mistakes",
    "eayr": "year",
    "capstone": "capstone",
    " kyo ": " corrections ",
    " nois ": " noise ",
}


def get_text_encoder(encoder: Optional[TextEncoder] = None) -> TextEncoder:
    if encoder is not None:
        return encoder
    from ml.pipeline import get_model
    return get_model().text_encoder


def _rule_based_clean(text: str) -> str:
    """Apply rule-based corrections and normalize whitespace."""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([?.!,;])", r"\1", text)

    lower = text.lower()
    for typo, correction in _CORRECTIONS.items():
        pattern = re.compile(re.escape(typo), re.IGNORECASE)
        text = pattern.sub(correction, text)

    text = text.strip()
    if text:
        text = text[0].upper() + text[1:]
        if text[-1:] not in ".!?":
            text += "."
    return text


def _extract_keywords(text: str) -> list[str]:
    """Extract simple content keywords from cleaned text."""
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "on",
        "at", "by", "for", "with", "about", "as", "into", "through", "during",
        "and", "or", "but", "if", "because", "while", "this", "that", "these",
        "those", "it", "its", "he", "she", "they", "we", "i", "you", "my",
        "his", "her", "their", "our", "your", "not", "no", "so",
    }
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    seen = set()
    keywords = []
    for w in words:
        if w not in stopwords and w not in seen:
            seen.add(w)
            keywords.append(w)
    return keywords[:20]


def _detect_entities(text: str) -> dict:
    """Simple rule-based named entity detection."""
    lower = text.lower()
    entities = {}

    # Player / person names
    person_patterns = [
        r"\b(dhoni|m\.?s\.?\s*dhoni|msd|kohli|rohit|sachin|virat|bumrah)\b",
        r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b",
    ]
    for pattern in person_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            entities["person"] = match.group(1)
            break

    # Actions
    action_patterns = [
        (r"\b(hit|struck|smashed|pulled|drove|swept|cut)\b", "batting_action"),
        (r"\b(running|sprinting|chasing|fielding|bowling)\b", "movement_action"),
        (r"\b(catch|caught|dropped|missed)\b", "fielding_action"),
    ]
    for pattern, label in action_patterns:
        if re.search(pattern, lower):
            entities[label] = True

    # Cricket-specific
    if re.search(r"\b(six|6|maximum|boundary|four|4)\b", lower):
        entities["scoring_event"] = True
    if re.search(r"\b(cricket|bat|ball|wicket|stumps|crease|pitch)\b", lower):
        entities["domain"] = "cricket"
    if re.search(r"\b(stadium|arena|ground|venue)\b", lower):
        entities["location_type"] = "stadium"

    return entities


def preprocess_text(
    text: str,
    source: str = "typed",
    encoder: Optional[TextEncoder] = None,
    use_llm_correction: bool = True,
) -> dict:
    if text is None:
        raise ValueError("Text input is None.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text exceeds max length of {MAX_TEXT_CHARS} characters.")

    # Step 1: Rule-based cleaning
    rule_cleaned = _rule_based_clean(text)
    if not rule_cleaned.strip():
        raise ValueError("Text is empty after cleaning.")

    # Step 2: LLM-powered correction (when available)
    llm_correction_info = {"llm_corrected": False, "corrections_made": False}
    final_cleaned = rule_cleaned
    if use_llm_correction:
        try:
            from backend.app.services.llm_synthesis import correct_text_with_llm
            llm_result = correct_text_with_llm(rule_cleaned)
            if llm_result.get("llm_corrected") and llm_result.get("corrected"):
                final_cleaned = llm_result["corrected"]
                llm_correction_info = llm_result
        except Exception:
            pass  # LLM unavailable — rule-based is sufficient

    # Step 3: Extract keywords and entities
    keywords = _extract_keywords(final_cleaned)
    entities = _detect_entities(final_cleaned)

    # Step 4: Encode
    enc = get_text_encoder(encoder)
    import torch
    with torch.no_grad():
        embedding = enc([final_cleaned]).detach().cpu()

    # Step 5: Quality scoring
    quality = text_quality(final_cleaned, source=source)

    return {
        "embedding": embedding,
        "quality": quality,
        "original_text": text,
        "rule_cleaned_text": rule_cleaned,
        "cleaned_text": final_cleaned,
        "source": source,
        "word_count": len(final_cleaned.split()),
        "keywords": keywords,
        "entities": entities,
        "llm_correction": llm_correction_info,
        "encoder_backend": enc.backend_name,
    }
