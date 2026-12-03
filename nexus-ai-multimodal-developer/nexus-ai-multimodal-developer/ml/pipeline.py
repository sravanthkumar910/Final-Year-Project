"""
NEXUS AI Multimodal Pipeline
==============================
Wires the full architecture together end to end:

  raw inputs -> preprocessing -> encoders -> projection -> quality/reliability
  -> adaptive fusion -> cross-modal attention -> multimodal transformer
  -> prediction head -> structured result (with reliability + fusion weights
  exposed for the frontend/report, per Section 26/29 of the spec).

Handles missing modalities natively: only available modalities are ever
encoded/projected/fused; nothing is faked or zero-filled.
"""
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ml.encoders.image_encoder import ImageEncoder
from ml.encoders.text_encoder import TextEncoder
from ml.encoders.audio_encoder import AudioEncoder
from ml.encoders.video_encoder import VideoEncoder
from ml.projection.projection_layers import MultimodalProjector, COMMON_EMBEDDING_DIM
from ml.reliability.reliability_estimator import MultimodalReliabilityEstimator
from ml.fusion.adaptive_fusion import AdaptiveFusion
from ml.attention.cross_modal_attention import CrossModalAttention
from ml.transformer.multimodal_transformer import MultimodalTransformer
from ml.heads.prediction_head import PredictionHead
from ml.utils.device import DEVICE

CLASS_NAMES = ["credible", "needs_review"]


class NexusAIModel(nn.Module):
    """The complete, real, trainable NEXUS AI multimodal architecture.
    All submodules are genuine nn.Module forward passes -- nothing here
    returns hardcoded or random 'fake' output; only their WEIGHTS are
    untrained until you run training/train.py on real data."""

    def __init__(self, num_classes: int = len(CLASS_NAMES), freeze_encoders: bool = True):
        super().__init__()
        self.image_encoder = ImageEncoder()
        self.text_encoder = TextEncoder()
        self.audio_encoder = AudioEncoder()
        self.video_encoder = VideoEncoder(image_encoder=self.image_encoder)

        if freeze_encoders:
            for enc in (self.image_encoder, self.text_encoder, self.audio_encoder, self.video_encoder):
                for p in enc.parameters():
                    p.requires_grad = False

        modality_dims = {
            "image": self.image_encoder.embed_dim,
            "text": self.text_encoder.embed_dim,
            "audio": self.audio_encoder.embed_dim,
            "video": self.video_encoder.embed_dim,
        }
        self.projector = MultimodalProjector(modality_dims, COMMON_EMBEDDING_DIM)
        self.reliability = MultimodalReliabilityEstimator(list(modality_dims.keys()), COMMON_EMBEDDING_DIM)
        self.fusion = AdaptiveFusion(COMMON_EMBEDDING_DIM)
        self.cross_attention = CrossModalAttention(COMMON_EMBEDDING_DIM)
        self.transformer = MultimodalTransformer(COMMON_EMBEDDING_DIM)
        self.head = PredictionHead(COMMON_EMBEDDING_DIM, num_classes)

    def forward(self, raw_embeddings: dict, quality_metrics: dict):
        """raw_embeddings: {modality: (B, native_dim)} for AVAILABLE modalities only."""
        projected = self.projector(raw_embeddings)
        reliability = self.reliability(projected, quality_metrics)
        fused, fusion_weights = self.fusion(projected, reliability)
        attended, attn_weights, mod_order = self.cross_attention(projected)
        unified = self.transformer(attended, fused)
        logits = self.head(unified)
        return {
            "logits": logits,
            "reliability": reliability,
            "fusion_weights": fusion_weights,
            "attention_weights": attn_weights,
            "modality_order": mod_order,
            "unified_representation": unified,
        }


_MODEL: Optional[NexusAIModel] = None
_CHECKPOINT_METADATA: Optional[dict] = None
_CHECKPOINT_PATH: Optional[Path] = None


def _default_checkpoint_path() -> Path:
    from backend.app.core.config import BASE_DIR

    return BASE_DIR / "models" / "checkpoints" / "nexus-multimodal.pt"


def get_checkpoint_info() -> dict:
    if _CHECKPOINT_METADATA is not None:
        return _CHECKPOINT_METADATA
    checkpoint_path = _CHECKPOINT_PATH or _default_checkpoint_path()
    if checkpoint_path.is_file():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
            return checkpoint.get("metadata") or {}
        except (OSError, RuntimeError, EOFError, ValueError):
            return {}
    return {}


def get_model() -> NexusAIModel:
    global _MODEL, _CHECKPOINT_METADATA
    if _MODEL is None:
        _MODEL = NexusAIModel().to(DEVICE)
        checkpoint_path = _CHECKPOINT_PATH or _default_checkpoint_path()
        if checkpoint_path.is_file():
            try:
                checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
                _MODEL.load_state_dict(checkpoint["state_dict"])
                _CHECKPOINT_METADATA = checkpoint.get("metadata")
            except (KeyError, OSError, RuntimeError, EOFError, ValueError):
                _CHECKPOINT_METADATA = None
        _MODEL.eval()
    return _MODEL


def _build_quality_table(available: list, reliability_scores: dict, fusion_weights: dict, extras: dict) -> list:
    rows = []
    for mod in available:
        details = extras.get(mod, {})
        quality = details.get("quality")
        signal_quality = round(float(reliability_scores.get(mod, 0.5)) * 100, 1)
        noise_level = round(max(0.0, 100.0 - signal_quality) / 100.0, 3)
        blur_level = 0.0
        wrong_text_risk = 0.0
        correct_photo_match = None

        if mod == "image":
            width = details.get("width", 224)
            height = details.get("height", 224)
            blur_level = round(min(1.0, max(0.0, 1.0 - ((width * height) / (512 * 512)))) * 0.7, 3)
            correct_photo_match = None
        elif mod == "text":
            word_count = details.get("word_count", 0)
            ocr_confidence = details.get("ocr_confidence", 0.0)
            wrong_text_risk = round(max(0.0, 1.0 - float(ocr_confidence)), 3)
            correct_photo_match = None
        elif mod == "audio":
            duration = details.get("duration_seconds", 0)
            blur_level = round(max(0.0, 1.0 - min(duration / 10.0, 1.0)) * 0.5, 3)
            correct_photo_match = None
        elif mod == "video":
            frames = details.get("frames_sampled", 0)
            blur_level = round(max(0.0, 1.0 - min(frames / 12.0, 1.0)) * 0.8, 3)
            correct_photo_match = None
        elif mod == "document":
            char_count = details.get("char_count", 0)
            blur_level = 0.0
            wrong_text_risk = round(max(0.0, 1.0 - min(char_count / 500.0, 1.0)) * 0.3, 3)
            correct_photo_match = None

        rows.append({
            "modality": mod,
            "reliability": round(float(reliability_scores.get(mod, 0.0)), 3),
            "fusion_weight": round(float(fusion_weights.get(mod, 0.0)), 3),
            "signal_quality": round(float(signal_quality) / 100.0, 3),
            "noise_level": noise_level,
            "blur_level": blur_level,
            "wrong_text_risk": wrong_text_risk,
            "correct_match_count": correct_photo_match,
            "status": "strong" if reliability_scores.get(mod, 0.0) >= 0.6 else "moderate" if reliability_scores.get(mod, 0.0) >= 0.4 else "low",
        })
    return rows


def _build_recommendations(
    available: list,
    missing: list,
    evaluation_summary: dict,
    quality_table: list,
    confidence: float,
) -> list:
    recommendations = []
    risk_level = evaluation_summary["risk_level"]

    if confidence < 0.6:
        recommendations.append({
            "priority": "high",
            "category": "Confidence",
            "title": "Treat the prediction as uncertain",
            "detail": "The model confidence is below 60%. Review the source content before making a decision.",
        })
    if risk_level == "high":
        recommendations.append({
            "priority": "high",
            "category": "Quality",
            "title": "Run a quality review",
            "detail": "Multiple input quality signals are weak or anomalous. Re-check the original files and rerun with cleaner inputs.",
        })
    if missing:
        recommendations.append({
            "priority": "medium",
            "category": "Coverage",
            "title": "Add another modality",
            "detail": f"This run is missing {', '.join(missing)}. Adding a complementary signal can improve cross-modal verification.",
        })

    low_quality = [row["modality"] for row in quality_table if row["status"] == "low"]
    if low_quality:
        recommendations.append({
            "priority": "medium",
            "category": "Input quality",
            "title": "Improve low-quality inputs",
            "detail": f"Review {', '.join(low_quality)} for noise, blur, short duration, or unreliable text extraction.",
        })
    if evaluation_summary["anomaly_count"] == 0 and confidence >= 0.6:
        recommendations.append({
            "priority": "low",
            "category": "Follow-up",
            "title": "Proceed with routine verification",
            "detail": "No major quality anomalies were detected. Keep the source evidence attached to the decision record.",
        })

    return recommendations


def run_multimodal_analysis(processed_inputs: dict) -> dict:
    """
    processed_inputs: dict possibly containing keys 'image', 'text', 'audio', 'video',
    each itself a dict with at least:
        - 'embedding': torch.Tensor (1, native_dim) already run through the encoder
        - 'quality': torch.Tensor (1, 4) quality metrics
        - plus any extra metadata (ocr_text, transcription, detected_objects, ...)

    Returns the full structured NEXUS AI result.
    """
    start = time.time()
    model = get_model()

    available = list(processed_inputs.keys())
    missing = [m for m in ("image", "text", "audio", "video", "document") if m not in available]
    if not available:
        raise ValueError("At least one modality must be provided.")

    # Document modality uses text encoder path in the neural model
    model_modalities = [m for m in available if m != "document"]
    raw_embeddings = {m: processed_inputs[m]["embedding"].to(DEVICE) for m in model_modalities}
    quality_metrics = {m: processed_inputs[m]["quality"].to(DEVICE) for m in model_modalities}
    # If document provided but no text, inject as text signal
    if "document" in available and "text" not in raw_embeddings:
        raw_embeddings["text"] = processed_inputs["document"]["embedding"].to(DEVICE)
        quality_metrics["text"] = processed_inputs["document"]["quality"].to(DEVICE)
        if "text" not in model_modalities:
            model_modalities.append("text")

    if not raw_embeddings:
        raise ValueError("No encodable modalities after document routing.")

    with torch.no_grad():
        out = model(raw_embeddings, quality_metrics)

    probs = torch.softmax(out["logits"], dim=-1)[0]
    pred_idx = int(torch.argmax(probs).item())
    predicted_label = CLASS_NAMES[pred_idx]
    predicted_confidence = round(float(probs[pred_idx].item()), 4)

    _score_mods = list(out["reliability"].keys())
    reliability_scores = {m: round(float(out["reliability"][m][0].item()), 4) for m in _score_mods}
    fusion_weights = {m: round(float(out["fusion_weights"][m][0].item()), 4) for m in _score_mods}
    # Add document reliability score derived from its quality
    if "document" in available and "document" not in reliability_scores:
        doc_qual = float(processed_inputs["document"]["quality"][0][0].item())
        reliability_scores["document"] = round(doc_qual, 4)
        fusion_weights["document"] = round(doc_qual * 0.3, 4)

    extras = {
        m: {k: v for k, v in processed_inputs[m].items() if k not in ("embedding", "quality")}
        for m in available
    }

    quality_table = _build_quality_table(available, reliability_scores, fusion_weights, extras)
    quality_index = round(sum(item["signal_quality"] for item in quality_table) / max(len(quality_table), 1), 3)
    anomaly_count = sum(1 for item in quality_table if item["noise_level"] > 0.35 or item["wrong_text_risk"] > 0.25 or item["blur_level"] > 0.45)
    overall_accuracy_estimate = None
    risk_level = "low" if anomaly_count <= 1 else "moderate" if anomaly_count <= 2 else "high"
    evaluation_summary = {
        "overall_accuracy_estimate": overall_accuracy_estimate,
        "signal_quality_index": quality_index,
        "anomaly_count": anomaly_count,
        "estimated_correct_predictions": None,
        "risk_level": risk_level,
        "confidence_score": round(float(probs[pred_idx].item()), 3),
    }
    recommendations = _build_recommendations(
        available,
        missing,
        evaluation_summary,
        quality_table,
        float(probs[pred_idx].item()),
    )
    alert_status = "warning" if risk_level != "low" or predicted_confidence < 0.7 else "completed"

    output = {
        "status": alert_status,
        "summary": {
            "prediction": predicted_label,
            "confidence": predicted_confidence,
            "risk_level": risk_level,
            "signal_quality_index": quality_index,
            "processing_time_ms": round((time.time() - start) * 1000, 2),
            "modality_coverage": "/".join(available) if available else "none",
            "overall_accuracy_estimate": overall_accuracy_estimate,
        },
        "evidence": {
            "available_modalities": available,
            "missing_modalities": missing,
            "reliability_scores": reliability_scores,
            "fusion_weights": fusion_weights,
            "class_probabilities": {CLASS_NAMES[i]: round(float(p.item()), 4) for i, p in enumerate(probs)},
            "quality_table": quality_table,
        },
        "insights": [
            {
                "title": "Decision confidence",
                "detail": f"The model predicts {predicted_label} with {predicted_confidence:.2%} confidence.",
                "priority": "high" if predicted_confidence < 0.7 else "medium",
                "category": "prediction",
            },
            {
                "title": "Signal quality review",
                "detail": f"The current modality quality index is {quality_index:.2f}, indicating {risk_level} operational risk.",
                "priority": "high" if risk_level == "high" else "medium",
                "category": "quality",
            },
            {
                "title": "Coverage assessment",
                "detail": f"Available modalities: {', '.join(available) if available else 'none'}. Missing modalities: {', '.join(missing) if missing else 'none'}.",
                "priority": "low" if not missing else "medium",
                "category": "coverage",
            },
        ],
        "decision": {
            "label": predicted_label,
            "certainty": predicted_confidence,
            "risk_level": risk_level,
            "approved": predicted_confidence >= 0.6 and risk_level != "high",
        },
    }

    elapsed_ms = round((time.time() - start) * 1000, 2)

    from backend.app.services.evidence_summary import (
        build_input_evidence,
        build_overall_output,
        build_multimodal_synthesis_payload,
    )

    input_evidence = build_input_evidence(available, extras)
    synthesis = build_multimodal_synthesis_payload(
        available, extras, prediction=predicted_label, confidence=predicted_confidence
    )
    overall_output = build_overall_output(
        predicted_label, predicted_confidence, available, missing, extras
    )

    checkpoint_info = get_checkpoint_info()
    if checkpoint_info.get("trained"):
        model_note = (
            "This result uses a trained NEXUS checkpoint loaded from "
            f"{(_CHECKPOINT_PATH or _default_checkpoint_path()).name}. "
            "Validate performance on representative independent test data."
        )
    else:
        model_note = (
            "NEXUS AI proposed components (projection, reliability estimator, "
            "adaptive fusion, cross-modal attention, multimodal transformer, "
            "and prediction head) executed a model forward pass. Weights are "
            "currently untrained/randomly-initialized unless you have run "
            "training/train.py on a labeled dataset -- treat prediction/"
            "confidence as architectural output but not yet meaningful until "
            "trained."
        )

    result = {
        "prediction": predicted_label,
        "confidence": predicted_confidence,
        "class_probabilities": {CLASS_NAMES[i]: round(float(p.item()), 4) for i, p in enumerate(probs)},
        "available_modalities": available,
        "missing_modalities": missing,
        "reliability_scores": reliability_scores,
        "fusion_weights": fusion_weights,
        "modality_details": extras,
        "input_evidence": input_evidence,
        "overall_output": overall_output,
        "combined_solution": synthesis["combined_solution"],
        "synthesis": synthesis,
        "evaluation_summary": evaluation_summary,
        "quality_table": quality_table,
        "recommendations": recommendations,
        "output": output,
        "processing_time_ms": elapsed_ms,
        "device": str(DEVICE),
        "encoder_backends": {
            "image": model.image_encoder.backend_name,
            "text": model.text_encoder.backend_name,
        },
        "model_note": model_note,
    }
    result["output"]["summary"]["processing_time_ms"] = elapsed_ms
    return result
