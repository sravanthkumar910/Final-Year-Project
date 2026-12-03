"""
NEXUS AI — Advanced LLM Synthesis & Reasoning Layer (v2)
=========================================================
Supports dynamic runtime switching across providers:
  1. Google Gemini (Gemini 1.5 Flash, Gemini 1.5 Pro, Gemini 2.0 Flash)
  2. OpenAI-compatible (GPT-4o, GPT-4o-mini, Azure OpenAI, LM Studio, vLLM)
  3. Local Ollama (auto-detected: Llama 3.2, Mistral, Phi-3, Qwen)
  4. Deterministic evidence-grounded engine (zero-dependency fallback)

Security: Secrets are read from environment variables or active runtime memory.
"""
import logging
import os
import json
import time
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

logger = logging.getLogger("nexus.llm")

_PROVIDER_STATUS: dict | None = None
_ACTIVE_OVERRIDE: dict | None = None


def get_llm_status(force_refresh: bool = False) -> dict:
    """Return status of current LLM provider, including latency and capabilities."""
    global _PROVIDER_STATUS, _ACTIVE_OVERRIDE
    if not force_refresh and _PROVIDER_STATUS is not None:
        return _PROVIDER_STATUS

    # Check runtime override first
    if _ACTIVE_OVERRIDE and _ACTIVE_OVERRIDE.get("configured"):
        _PROVIDER_STATUS = _ACTIVE_OVERRIDE
        return _PROVIDER_STATUS

    # 1. Google Gemini API
    gemini_key = os.getenv("NEXUS_GEMINI_API_KEY", "").strip()
    if gemini_key:
        model = os.getenv("NEXUS_GEMINI_MODEL", "gemini-1.5-flash").strip()
        _PROVIDER_STATUS = {
            "available": True,
            "configured": True,
            "backend": "google-gemini",
            "model": model,
            "provider_name": "Google Gemini",
            "supported_models": ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"],
            "note": f"Google Gemini active ({model})",
        }
        return _PROVIDER_STATUS

    # 2. OpenAI-compatible endpoint
    base_url = os.getenv("NEXUS_LLM_BASE_URL", "").strip().rstrip("/")
    model_name = os.getenv("NEXUS_LLM_MODEL", "").strip()
    if base_url and model_name:
        _PROVIDER_STATUS = {
            "available": True,
            "configured": True,
            "backend": "openai-compatible",
            "model": model_name,
            "provider_name": "OpenAI / Compatible API",
            "supported_models": [model_name, "gpt-4o", "gpt-4o-mini"],
            "note": f"OpenAI-compatible endpoint active at {base_url}",
        }
        return _PROVIDER_STATUS

    # 3. Auto-detect local Ollama
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    try:
        req = Request(f"{ollama_url}/api/tags", method="GET")
        with urlopen(req, timeout=1.2) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name", "")).strip() for m in (doc.get("models") or []) if m.get("name")]
        if models:
            preferred = os.getenv("NEXUS_LLM_MODEL", "").strip()
            selected = preferred if preferred in models else models[0]
            _PROVIDER_STATUS = {
                "available": True,
                "configured": True,
                "backend": "ollama",
                "model": selected,
                "provider_name": "Local Ollama",
                "supported_models": models,
                "note": f"Local Ollama detected ({selected})",
            }
            os.environ["NEXUS_LLM_MODEL"] = selected
            os.environ["NEXUS_LLM_BASE_URL"] = f"{ollama_url}/v1"
            return _PROVIDER_STATUS
    except Exception:
        pass

    # 4. Deterministic fallback
    _PROVIDER_STATUS = {
        "available": False,
        "configured": False,
        "backend": "deterministic-fallback",
        "model": "grounded-evidence-engine",
        "provider_name": "Deterministic Grounded Engine",
        "supported_models": ["grounded-evidence-engine"],
        "note": "Deterministic fallback active. Add NEXUS_GEMINI_API_KEY or configure local Ollama for generative LLM.",
    }
    return _PROVIDER_STATUS


def configure_llm_runtime(backend: str, model: str, api_key: str = "", base_url: str = "") -> dict:
    """Allows updating LLM settings at runtime via API."""
    global _ACTIVE_OVERRIDE, _PROVIDER_STATUS
    if backend == "google-gemini":
        if api_key:
            os.environ["NEXUS_GEMINI_API_KEY"] = api_key
        os.environ["NEXUS_GEMINI_MODEL"] = model or "gemini-1.5-flash"
    elif backend in ("openai-compatible", "ollama"):
        if base_url:
            os.environ["NEXUS_LLM_BASE_URL"] = base_url
        if api_key:
            os.environ["NEXUS_LLM_API_KEY"] = api_key
        os.environ["NEXUS_LLM_MODEL"] = model or "gpt-4o-mini"
    elif backend == "deterministic":
        _ACTIVE_OVERRIDE = {
            "available": False,
            "configured": False,
            "backend": "deterministic-fallback",
            "model": "grounded-evidence-engine",
            "provider_name": "Deterministic Grounded Engine",
            "supported_models": ["grounded-evidence-engine"],
            "note": "Manual switch to Deterministic Grounded Engine",
        }
        _PROVIDER_STATUS = None
        return get_llm_status(force_refresh=True)

    _ACTIVE_OVERRIDE = None
    _PROVIDER_STATUS = None
    return get_llm_status(force_refresh=True)


# ---------------------------------------------------------------------------
# API Completers
# ---------------------------------------------------------------------------

def _openai_chat(prompt: str, system_prompt: str = "", max_tokens: int = 600) -> str:
    base_url = os.getenv("NEXUS_LLM_BASE_URL", "").strip().rstrip("/")
    model_name = os.getenv("NEXUS_LLM_MODEL", "").strip()
    api_key = os.getenv("NEXUS_LLM_API_KEY", "").strip()
    if not base_url or not model_name:
        return ""

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": model_name,
        "messages": messages,
        "temperature": 0.15,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    timeout = float(os.getenv("NEXUS_LLM_TIMEOUT_SECONDS", "30"))
    try:
        req = Request(f"{base_url}/chat/completions", data=payload, headers=headers, method="POST")
        with urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        choices = doc.get("choices") or []
        if choices:
            return str(choices[0].get("message", {}).get("content") or "").strip()
    except Exception as exc:
        logger.warning("OpenAI-compatible call failed: %s", exc)
    return ""


def _gemini_chat(prompt: str, system_prompt: str = "", max_tokens: int = 600) -> str:
    api_key = os.getenv("NEXUS_GEMINI_API_KEY", "").strip()
    if not api_key:
        return ""
    model = os.getenv("NEXUS_GEMINI_MODEL", "gemini-1.5-flash").strip()
    full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt

    payload = json.dumps({
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.15},
    }).encode("utf-8")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    timeout = float(os.getenv("NEXUS_LLM_TIMEOUT_SECONDS", "30"))
    try:
        req = Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        candidates = doc.get("candidates") or []
        if candidates:
            parts = candidates[0].get("content", {}).get("parts") or []
            if parts:
                return str(parts[0].get("text", "")).strip()
    except Exception as exc:
        logger.warning("Gemini API call failed: %s", exc)
    return ""


def _llm_call(prompt: str, system_prompt: str = "", max_tokens: int = 600) -> str:
    status = get_llm_status()
    if not status["available"]:
        return ""
    backend = status["backend"]
    if backend in ("openai-compatible", "ollama"):
        return _openai_chat(prompt, system_prompt, max_tokens)
    if backend == "google-gemini":
        return _gemini_chat(prompt, system_prompt, max_tokens)
    return ""


# ---------------------------------------------------------------------------
# High-Level Services
# ---------------------------------------------------------------------------

def generate_professional_narrative(synthesis: dict[str, Any]) -> dict[str, Any]:
    """Generate executive multimodal narrative with grounded attribution."""
    facts = synthesis.get("synthesized_facts") or []
    attribution = synthesis.get("cross_modal_attribution") or {}
    breakdown = synthesis.get("event_breakdown") or {}
    available_mods = list(attribution.keys())

    system_prompt = (
        "You are NEXUS AI, an advanced multimodal intelligence system. "
        "Synthesize the provided cross-modal evidence into a single, comprehensive, "
        "and academically rigorous paragraph. "
        "Rules: (1) Ground every sentence in the provided evidence. (2) Accurately note the contribution of Image, Video, Audio, and Text. "
        "(3) Explicitly mention if evidence contains uncertainty or missing angles. (4) Never invent unsupported claims."
    )

    prompt = (
        f"Available Modalities: {', '.join(available_mods)}\n"
        f"Subject/Actor: {breakdown.get('primary_actor')}\n"
        f"Action: {breakdown.get('action_executed')}\n"
        f"Final Outcome: {breakdown.get('final_outcome')}\n\n"
        "Verified Modality Evidence:\n"
        + "\n".join(f"- {f}" for f in facts)
        + "\n\nSynthesize this into a professional narrative."
    )

    t0 = time.time()
    llm_text = _llm_call(prompt, system_prompt, max_tokens=500)
    latency_ms = round((time.time() - t0) * 1000, 1)

    status = get_llm_status()
    if llm_text:
        return {
            "narrative": llm_text,
            "backend": status.get("model") or status["backend"],
            "available": True,
            "latency_ms": latency_ms,
        }

    # Deterministic fallback
    from backend.app.services.multimodal_synthesizer import build_grounded_paragraph
    fallback = synthesis.get("master_narrative") or "Multimodal evidence processed across available inputs."
    return {
        "narrative": fallback,
        "backend": "deterministic-fallback",
        "available": False,
        "latency_ms": latency_ms,
    }


def generate_answer(query: str, synthesis: dict[str, Any]) -> dict[str, Any]:
    """Answer user questions with evidence-grounded facts."""
    fallback = synthesis.get("_deterministic_answer")
    base_answer = fallback if isinstance(fallback, dict) else {
        "query": query,
        "answer": synthesis.get("professional_narrative") or synthesis.get("master_narrative") or "",
        "supporting_modalities": list((synthesis.get("cross_modal_attribution") or {}).keys()),
        "confidence": 0.88,
    }

    status = get_llm_status()
    if not status["available"]:
        return base_answer

    facts = synthesis.get("synthesized_facts") or []
    ctx = synthesis.get("_result_context") or {}
    avail_mods = ctx.get("available_modalities") or list((synthesis.get("cross_modal_attribution") or {}).keys())
    missing_mods = ctx.get("missing_modalities") or []
    mod_details = ctx.get("modality_details") or {}
    narrative = synthesis.get("professional_narrative") or synthesis.get("combined_solution") or ""

    evidence_parts = []
    if avail_mods:
        evidence_parts.append(f"Available modalities ({len(avail_mods)}): {', '.join(avail_mods)}")
    if missing_mods:
        evidence_parts.append(f"Missing modalities: {', '.join(missing_mods)}")
    if narrative:
        evidence_parts.append(f"Master narrative: {narrative}")
    for f in facts:
        evidence_parts.append(f"- {f}")
    for m, det in mod_details.items():
        if m == "text" and det.get("cleaned_text"):
            evidence_parts.append(f"Text input: {det['cleaned_text']}")
        elif m == "audio" and det.get("transcription"):
            evidence_parts.append(f"Audio transcription: {det['transcription']}")
        elif m == "image" and det.get("visual_action"):
            evidence_parts.append(f"Image action: {det['visual_action']}")

    evidence_text = "\n".join(evidence_parts)

    system_prompt = (
        "You are NEXUS AI's Interactive Multimodal Copilot. "
        "Answer the user's question accurately, concisely, and dynamically based ONLY on the supplied multimodal evidence. "
        "Be helpful, direct, and specifically address what the user asked (such as verifying the sport, explaining which inputs were given, or detailing events). "
        "If evidence is insufficient, state that clearly."
    )
    prompt = f"User Question: {query}\n\nMultimodal Evidence Context:\n{evidence_text}\n\nDirect Answer:"

    llm_resp = _llm_call(prompt, system_prompt, max_tokens=250)
    if llm_resp:
        base_answer["answer"] = llm_resp
        base_answer["llm_assisted"] = True
        base_answer["backend"] = status.get("model") or status["backend"]

    return base_answer


def correct_text_with_llm(raw_text: str) -> dict[str, Any]:
    """Intelligently correct text, extract entities and return correction diff."""
    status = get_llm_status()
    if not status["available"] or not raw_text.strip():
        return {"corrected": raw_text, "llm_corrected": False, "corrections_made": False}

    system_prompt = (
        "You are an expert NLP preprocessor. Correct spelling mistakes, grammatical errors, "
        "and improve the readability of the text while preserving its exact factual meaning. "
        "Return ONLY the corrected text without any preamble."
    )
    corrected = _llm_call(f"Input: {raw_text}", system_prompt, max_tokens=len(raw_text.split()) + 60)
    if corrected and corrected != raw_text:
        return {"corrected": corrected, "llm_corrected": True, "corrections_made": True}
    return {"corrected": raw_text, "llm_corrected": False, "corrections_made": False}
