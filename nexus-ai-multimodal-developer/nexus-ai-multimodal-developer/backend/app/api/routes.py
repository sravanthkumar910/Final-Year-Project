import datetime
import logging
import os
import shutil
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.app.database.db import get_session, AnalysisResult, Experiment, TrainingRun
from backend.app.services.report_service import generate_pdf_report
from backend.app.core.config import MAX_UPLOAD_MB, UPLOADS_DIR, BASE_DIR

from preprocessing.image_processor import preprocess_image
from preprocessing.text_processor import preprocess_text
from preprocessing.audio_processor import preprocess_audio
from preprocessing.video_processor import preprocess_video
from ml.pipeline import run_multimodal_analysis, get_model
from ml.utils.device import DEVICE
from ml.projection.projection_layers import COMMON_EMBEDDING_DIM

logger = logging.getLogger("nexus.api")
router = APIRouter(prefix="/api/v1")
control_router = APIRouter(prefix="/api")

ALLOWED_UPLOADS = {
    "audio": {".mp3", ".wav", ".m4a"},
    "image": {".jpg", ".jpeg", ".png"},
    "video": {".mp4", ".avi", ".mov"},
    "document": {".csv", ".json", ".jsonl", ".txt", ".pdf"},
}


class TrainingRequest(BaseModel):
    epochs: int = Field(default=5, ge=1, le=1000)
    batch_size: int = Field(default=16, ge=1, le=512)
    learning_rate: float = Field(default=1e-4, gt=0, le=1)
    dataset: str = "synthetic"


class ExperimentCreateRequest(BaseModel):
    name: str = Field(min_length=3, max_length=120)
    research_question: str = Field(min_length=10, max_length=2000)
    hypothesis: str = Field(min_length=5, max_length=2000)
    setup: str = Field(default="", max_length=4000)
    status: Literal["planned", "completed"] = "planned"
    observations: str = Field(default="", max_length=4000)

    @field_validator("name", "research_question", "hypothesis", "setup", "observations", mode="before")
    @classmethod
    def trim_text(cls, value):
        return value.strip() if isinstance(value, str) else value


def _validate_upload(upload: UploadFile, modality: str) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOADS[modality]:
        allowed = ", ".join(sorted(ALLOWED_UPLOADS[modality]))
        raise HTTPException(415, f"Unsupported {modality} format. Use: {allowed}")
    return suffix


async def _store_upload(upload: UploadFile, modality: str) -> dict:
    suffix = _validate_upload(upload, modality)
    data = await _read_limited(upload)
    destination = UPLOADS_DIR / modality
    destination.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4()}{suffix}"
    stored_file = destination.joinpath(stored_name)
    stored_file.write_bytes(data)
    try:
        stored_rel_path = str(stored_file.relative_to(BASE_DIR))
    except ValueError:
        stored_rel_path = str(stored_file)
    return {
        "id": stored_name.rsplit(".", 1)[0],
        "filename": upload.filename,
        "modality": modality,
        "size_bytes": len(data),
        "path": stored_rel_path,
    }


async def _read_limited(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB}MB limit.")
    return data


def _persist(db: Session, result: dict, report_path: str = None) -> AnalysisResult:
    row = AnalysisResult(
        available_modalities=result["available_modalities"],
        missing_modalities=result["missing_modalities"],
        reliability_scores=result["reliability_scores"],
        fusion_weights=result["fusion_weights"],
        prediction=result["prediction"],
        confidence=result["confidence"],
        class_probabilities=result["class_probabilities"],
        modality_details=result["modality_details"],
        input_evidence=result.get("input_evidence", []),
        synthesis=result.get("synthesis", {}),
        overall_output=result.get("overall_output"),
        combined_solution=result.get("combined_solution"),
        evaluation_summary=result.get("evaluation_summary", {}),
        quality_table=result.get("quality_table", []),
        recommendations=result.get("recommendations", []),
        output=result.get("output", {}),
        processing_time_ms=result["processing_time_ms"],
        device=result["device"],
        encoder_backends=result["encoder_backends"],
        model_note=result["model_note"],
        report_path=report_path,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@router.get("/model/info")
def model_info():
    model = get_model()
    from backend.app.services.llm_synthesis import get_llm_status
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "architecture": "NEXUS AI Multimodal Developer",
        "proposed_components": [
            "MultimodalProjector", "MultimodalReliabilityEstimator", "AdaptiveFusion",
            "CrossModalAttention", "MultimodalTransformer", "PredictionHead",
        ],
        "pretrained_encoders": {
            "image": model.image_encoder.backend_name,
            "text": model.text_encoder.backend_name,
            "audio": "whisper (lazy-loaded) + librosa MFCC",
            "video": "per-frame image encoder + temporal transformer",
        },
        "common_embedding_dim": COMMON_EMBEDDING_DIM,
        "num_parameters": n_params,
        "llm_synthesis": {
            "configured": get_llm_status()["available"],
            "model": get_llm_status()["model"] or "deterministic evidence synthesizer",
            "backend": get_llm_status()["backend"],
        },
    }


@router.post("/multimodal/analyze")
async def analyze_multimodal(
    image: UploadFile = File(None),
    text: str = Form(None),
    audio: UploadFile = File(None),
    video: UploadFile = File(None),
    document: UploadFile = File(None),
    generate_report: bool = Form(True),
    db: Session = Depends(get_session),
):
    if not any([image, text, audio, video, document]):
        raise HTTPException(400, "At least one modality (image, text, audio, video, document) is required.")

    processed = {}
    try:
        if image is not None:
            processed["image"] = preprocess_image(await _read_limited(image))
        if text is not None and text.strip():
            processed["text"] = preprocess_text(text)
        if audio is not None:
            processed["audio"] = preprocess_audio(await _read_limited(audio))
        if video is not None:
            suffix = _validate_upload(video, "video")
            processed["video"] = preprocess_video(
                await _read_limited(video), filename=video.filename or f"video{suffix}"
            )
        if document is not None:
            from preprocessing.document_processor import preprocess_document
            doc_suffix = _validate_upload(document, "document")
            processed["document"] = preprocess_document(
                await _read_limited(document),
                filename=document.filename or f"document{doc_suffix}"
            )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Preprocessing failed")
        raise HTTPException(500, f"Preprocessing error: {exc}") from exc

    try:
        result = run_multimodal_analysis(processed)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Model inference failed")
        raise HTTPException(500, f"Inference error: {exc}") from exc

    result["timestamp"] = datetime.datetime.now(datetime.UTC).isoformat()
    row = _persist(db, result)

    report_path = None
    if generate_report:
        report_path = generate_pdf_report(row.id, result)
        row.report_path = report_path
        db.commit()

    return {"id": row.id, **result, "report_path": report_path}


@router.post("/analyze/image")
async def analyze_image_only(image: UploadFile = File(...)):
    try:
        return preprocess_image(await _read_limited(image))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        pass


@router.post("/analyze/text")
async def analyze_text_only(text: str = Form(...)):
    try:
        return preprocess_text(text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/analyze/audio")
async def analyze_audio_only(audio: UploadFile = File(...)):
    try:
        return preprocess_audio(await _read_limited(audio))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/analyze/video")
async def analyze_video_only(video: UploadFile = File(...)):
    try:
        suffix = _validate_upload(video, "video")
        return preprocess_video(
            await _read_limited(video), filename=video.filename or f"video{suffix}"
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class LLMConfigureRequest(BaseModel):
    backend: str
    model: str = ""
    api_key: str = ""
    base_url: str = ""


class TextEnhanceRequest(BaseModel):
    text: str


@router.get("/llm/status")
def llm_status():
    from backend.app.services.llm_synthesis import get_llm_status
    return get_llm_status(force_refresh=True)


@router.post("/llm/configure")
def configure_llm_endpoint(req: LLMConfigureRequest):
    from backend.app.services.llm_synthesis import configure_llm_runtime
    return configure_llm_runtime(req.backend, req.model, req.api_key, req.base_url)


@router.post("/text/enhance")
def enhance_text_endpoint(req: TextEnhanceRequest):
    from preprocessing.text_processor import preprocess_text
    return preprocess_text(req.text, use_llm_correction=True)


@router.get("/samples/manifest")
def list_sample_scenarios():
    """Return catalog of pre-packaged multimodal sample scenarios with downloadable files."""
    samples_dir = BASE_DIR / "sample_inputs"
    manifest = []
    domain_meta = {
        "01_cricket_sports": {
            "id": "cricket",
            "title": "🏏 Sports: Cricket Match",
            "description": "Helicopter shot batting, running between wickets, crowd cheer acoustics, and ball tracking trajectory.",
            "preset_text": "Dhoni hit the ball with high precision as a helicopter shot, and was seen running between the stumps towards the crease to secure the score in the stadium, while the catch was missed in the outfield allowing the ball to clear the boundary for a decisive six.",
        },
        "02_healthcare_trauma": {
            "id": "medical",
            "title": "🏥 Healthcare: Clinical Trauma",
            "description": "Thoracic radiography X-ray, respiratory wheezing audio, SpO2 telemetry dataset, and patient diagnosis.",
            "preset_text": "Patient admitted with acute thoracic blunt trauma displaying sudden dyspnea, wheezing respiratory sounds, oxygen saturation at 88%, and CT scan confirming a 5th-rib fracture before oxygenation therapy stabilized vitals.",
        },
        "03_autonomous_vehicle": {
            "id": "vehicle",
            "title": "🚗 Transport: Autonomous Driving",
            "description": "Dashcam forward perception view, pedestrian crossing bounding box, ABS brake pressure telemetry table.",
            "preset_text": "Autonomous vehicle cruising at 45 km/h detected an unexpected pedestrian entering the zebra crossing, immediately triggering emergency ABS acoustic braking and controlled evasive deceleration to stop safely 1.8m before impact.",
        },
        "04_disaster_drone_sar": {
            "id": "disaster",
            "title": "🛡️ Disaster: Drone SAR Recon",
            "description": "FLIR thermal infrared survivor heat signatures, floodwater telemetry table, and reconnaissance brief.",
            "preset_text": "Reconnaissance drone surveyed the flood disaster sector, using thermal infrared imaging to locate three stranded survivors on a rooftop, verifying distress radio acoustic beacons, and dispatching amphibious evacuation routes.",
        },
    }

    if samples_dir.is_dir():
        for d in sorted(samples_dir.iterdir()):
            if d.is_dir() and d.name in domain_meta:
                meta = domain_meta[d.name]
                files = []
                for f in sorted(d.iterdir()):
                    if f.is_file():
                        files.append({
                            "name": f.name,
                            "size_bytes": f.stat().st_size,
                            "extension": f.suffix.lower(),
                            "url": f"/api/v1/samples/{d.name}/{f.name}",
                        })
                manifest.append({**meta, "folder": d.name, "files": files})
    return manifest


@router.get("/samples/{folder}/{filename}")
def get_sample_file(folder: str, filename: str):
    """Download an authentic sample input file."""
    safe_folder = Path(folder).name
    safe_filename = Path(filename).name
    file_path = BASE_DIR / "sample_inputs" / safe_folder / safe_filename
    if not file_path.is_file():
        raise HTTPException(404, f"Sample file not found: {safe_filename}")

    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".mp4": "video/mp4",
        ".csv": "text/csv",
        ".json": "application/json",
        ".txt": "text/plain",
    }
    media_type = media_types.get(file_path.suffix.lower(), "application/octet-stream")
    return FileResponse(file_path, media_type=media_type, filename=safe_filename)


@router.get("/results/{result_id}")
def get_result(result_id: str, db: Session = Depends(get_session)):
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    return row


@router.post("/results/{result_id}/ask")
def ask_result(result_id: str, payload: dict, db: Session = Depends(get_session)):
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    query = str(payload.get("query", "")).strip()
    if not query:
        raise HTTPException(422, "Query must not be empty.")
    from backend.app.services.multimodal_synthesizer import answer_multimodal_query
    from backend.app.services.llm_synthesis import generate_answer

    synthesis = row.synthesis or {}
    result_context = {
        "available_modalities": row.available_modalities or [],
        "missing_modalities": row.missing_modalities or [],
        "modality_details": row.modality_details or {},
        "input_evidence": row.input_evidence or [],
        "prediction": row.prediction,
        "confidence": row.confidence,
        "overall_output": row.overall_output,
        "combined_solution": row.combined_solution,
        "quality_table": row.quality_table or [],
    }
    deterministic = answer_multimodal_query(query, synthesis, result_context=result_context)
    synthesis["_deterministic_answer"] = deterministic
    synthesis["_result_context"] = result_context
    return generate_answer(query, synthesis)


@router.get("/results/{result_id}/structured")
def get_structured_result(result_id: str, db: Session = Depends(get_session)):
    """Return spec-compliant structured JSON for the result."""
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    synthesis = row.synthesis or {}
    modalities_dict = {}
    for mod in (row.available_modalities or []):
        details = (row.modality_details or {}).get(mod, {})
        if mod == "image":
            modalities_dict[mod] = {
                "description": details.get("visual_action") or "Visual scene analyzed",
                "quality_score": round(float((row.reliability_scores or {}).get(mod, 0.0)), 3),
                "detected_objects": details.get("detected_objects") or [],
                "ocr_text": details.get("ocr_text"),
                "scene": details.get("scene"),
            }
        elif mod == "audio":
            modalities_dict[mod] = {
                "transcription": details.get("transcription"),
                "quality_score": round(float((row.reliability_scores or {}).get(mod, 0.0)), 3),
                "duration_seconds": details.get("duration_seconds"),
                "enhancement": details.get("enhancement") or {},
            }
        elif mod == "text":
            modalities_dict[mod] = {
                "corrected_text": details.get("cleaned_text"),
                "original_text": details.get("original_text"),
                "quality_score": round(float((row.reliability_scores or {}).get(mod, 0.0)), 3),
                "keywords": details.get("keywords") or [],
                "entities": details.get("entities") or {},
            }
        elif mod == "video":
            modalities_dict[mod] = {
                "event_description": details.get("video_action") or "Video frames analyzed",
                "quality_score": round(float((row.reliability_scores or {}).get(mod, 0.0)), 3),
                "frames_sampled": details.get("frames_sampled"),
                "motion_profile": details.get("motion_profile") or [],
            }
        elif mod == "document":
            modalities_dict[mod] = {
                "format": details.get("format", "document").upper(),
                "char_count": details.get("char_count", 0),
                "quality_score": round(float((row.reliability_scores or {}).get(mod, 0.0)), 3),
                "keywords": details.get("keywords") or [],
                "preview": (details.get("preview_text") or "")[:200],
            }

    for mod in (row.missing_modalities or []):
        modalities_dict[mod] = {"available": False, "quality_score": 0.0}

    return {
        "event_title": synthesis.get("headline") or "Multimodal Analysis Result",
        "modalities": modalities_dict,
        "fusion": {
            "availability": {m: (m in (row.available_modalities or [])) for m in ("image", "audio", "text", "video", "document")},
            "reliability_scores": row.reliability_scores or {},
            "fusion_weights": row.fusion_weights or {},
            "pairwise_coherence": synthesis.get("pairwise_coherence") or {},
            "cross_modal_agreement": synthesis.get("cross_modal_agreement"),
        },
        "final_summary": synthesis.get("professional_narrative") or row.overall_output or row.combined_solution or "",
        "confidence": row.confidence,
        "prediction": row.prediction,
        "uncertainties": [r["detail"] for r in (row.recommendations or []) if r.get("priority") == "high"],
        "chronological_timeline": synthesis.get("chronological_timeline") or [],
        "processing_time_ms": row.processing_time_ms,
        "llm_backend": synthesis.get("llm_synthesis", {}).get("backend") if synthesis.get("llm_synthesis") else None,
        "timestamp": row.timestamp.isoformat() if row.timestamp else None,
    }


@router.post("/results/{result_id}/narrative")
def regenerate_narrative(result_id: str, db: Session = Depends(get_session)):
    """Re-run LLM narrative generation for an existing result (useful after configuring API key)."""
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    from backend.app.services.llm_synthesis import generate_professional_narrative
    synthesis = row.synthesis or {}
    result = generate_professional_narrative(synthesis)
    if result.get("available"):
        synthesis["professional_narrative"] = result["narrative"]
        synthesis["llm_synthesis"] = result
        row.synthesis = synthesis
        row.overall_output = result["narrative"]
        db.commit()
    return {"narrative": result["narrative"], "backend": result["backend"], "available": result["available"]}


@router.get("/results/{result_id}/report")
def download_report(result_id: str, db: Session = Depends(get_session)):
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    report_path = Path(row.report_path) if row.report_path else None
    if report_path is None or not report_path.is_file():
        regenerated_payload = {
            "prediction": row.prediction,
            "confidence": row.confidence,
            "class_probabilities": row.class_probabilities or {},
            "available_modalities": row.available_modalities or [],
            "missing_modalities": row.missing_modalities or [],
            "reliability_scores": row.reliability_scores or {},
            "fusion_weights": row.fusion_weights or {},
            "modality_details": row.modality_details or {},
            "input_evidence": row.input_evidence or [],
            "overall_output": row.overall_output or "",
            "combined_solution": row.combined_solution or "",
            "synthesis": row.synthesis or {},
            "evaluation_summary": row.evaluation_summary or {},
            "quality_table": row.quality_table or [],
            "recommendations": row.recommendations or [],
            "output": row.output or {},
            "processing_time_ms": row.processing_time_ms,
            "device": row.device,
            "encoder_backends": row.encoder_backends or {},
            "model_note": row.model_note or "",
            "timestamp": row.timestamp.isoformat() if row.timestamp else "",
        }
        regenerated = generate_pdf_report(row.id, regenerated_payload)
        row.report_path = regenerated
        db.commit()
        report_path = Path(regenerated)
    return FileResponse(
        str(report_path), media_type="application/pdf",
        filename=f"nexus-ai-report-{result_id[:8]}.pdf",
    )


@router.get("/results/{result_id}/export/txt")
def download_txt_report(result_id: str, db: Session = Depends(get_session)):
    from fastapi.responses import Response
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    synthesis = row.synthesis or {}
    rel_lines = "\n".join(f"  - {k}: {v * 100:.1f}%" for k, v in (row.reliability_scores or {}).items())
    weight_lines = "\n".join(f"  - {k}: {v:.3f}" for k, v in (row.fusion_weights or {}).items())
    evidence_lines = "\n".join(f"[{item.get('modality', '').upper()}] {item.get('value') or 'Not provided'}" for item in (row.input_evidence or []))
    timeline_lines = "\n".join(f"{t.get('phase')}: {t.get('title')} ({t.get('status')}) - {t.get('detail')}" for t in (synthesis.get('chronological_timeline') or []))
    summary_text = synthesis.get('professional_narrative') or row.overall_output or row.combined_solution or 'No narrative generated.'

    text_content = f"""================================================================================
NEXUS AI MULTIMODAL ANALYSIS REPORT
================================================================================
Analysis ID: {row.id}
Timestamp: {row.timestamp.isoformat() if row.timestamp else 'N/A'}
Predicted Decision: {row.prediction} (Confidence: {row.confidence * 100:.1f}%)
Processing Latency: {row.processing_time_ms} ms

--------------------------------------------------------------------------------
1. MODALITY COVERAGE & RELIABILITY
--------------------------------------------------------------------------------
Available Modalities: {', '.join(row.available_modalities or [])}
Missing Modalities: {', '.join(row.missing_modalities or []) or 'None'}

Reliability Scores:
{rel_lines}

Adaptive Fusion Weights:
{weight_lines}

--------------------------------------------------------------------------------
2. MULTIMODAL UNIFIED NARRATIVE
--------------------------------------------------------------------------------
{summary_text}

--------------------------------------------------------------------------------
3. EXTRACTED MODALITY EVIDENCE
--------------------------------------------------------------------------------
{evidence_lines}

--------------------------------------------------------------------------------
4. RECONSTRUCTED CHRONOLOGICAL TIMELINE
--------------------------------------------------------------------------------
{timeline_lines}

================================================================================
Generated by NEXUS AI Multimodal System
================================================================================
"""
    return Response(
        content=text_content,
        media_type="text/plain",
        headers={"Content-Disposition": f"attachment; filename=nexus-report-{result_id[:8]}.txt"},
    )


@router.get("/results/{result_id}/export/json")
def download_json_report(result_id: str, db: Session = Depends(get_session)):
    import json
    from fastapi.responses import Response
    structured = get_structured_result(result_id, db)
    return Response(
        content=json.dumps(structured, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=nexus-report-{result_id[:8]}.json"},
    )


@router.get("/history")
def history(limit: int = 50, db: Session = Depends(get_session)):
    rows = db.query(AnalysisResult).order_by(AnalysisResult.timestamp.desc()).limit(limit).all()
    return rows


@router.delete("/history/{result_id}")
def delete_history(result_id: str, db: Session = Depends(get_session)):
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    if row.report_path:
        report_file = Path(row.report_path)
        if report_file.is_file():
            report_file.unlink()
    db.delete(row)
    db.commit()
    return {"deleted": result_id}


@control_router.get("/health")
def control_health():
    return {"status": "ok", "service": "nexus-api", "device": str(DEVICE)}


@control_router.post("/upload/{modality}")
async def upload_modality(modality: str, file: UploadFile = File(...)):
    if modality not in ALLOWED_UPLOADS:
        raise HTTPException(404, "Unknown modality. Use audio, image, or video.")
    return await _store_upload(file, modality)


@control_router.post("/analyze/text")
async def control_analyze_text(text: str = Form(...)):
    try:
        return preprocess_text(text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@control_router.post("/analyze/multimodal")
async def control_analyze_multimodal(
    image: UploadFile = File(None),
    text: str = Form(None),
    audio: UploadFile = File(None),
    video: UploadFile = File(None),
    document: UploadFile = File(None),
    generate_report: bool = Form(True),
    db: Session = Depends(get_session),
):
    return await analyze_multimodal(image, text, audio, video, document, generate_report, db)


@control_router.get("/results/{result_id}")
def control_get_result(result_id: str, db: Session = Depends(get_session)):
    row = db.get(AnalysisResult, result_id)
    if not row:
        raise HTTPException(404, "Result not found.")
    return row


@control_router.get("/models")
def list_models():
    model = get_model()
    checkpoint_available = any((BASE_DIR / "models" / "checkpoints").glob("*.pt"))
    return [{
        "id": "nexus-multimodal-v1",
        "name": "NEXUS AI Multimodal Developer",
        "architecture": "Reliability-aware adaptive fusion",
        "parameters": sum(p.numel() for p in model.parameters()),
        "embedding_dimension": COMMON_EMBEDDING_DIM,
        "status": "checkpoint_available" if checkpoint_available else "untrained",
    }]


@control_router.get("/datasets")
def list_datasets():
    dataset_root = BASE_DIR / "datasets"
    folders = ["raw", "processed", "train", "validation", "test", "metadata"]
    raw_root = dataset_root / "raw"
    training_files = []
    if raw_root.exists():
        training_files = [
            {
                "filename": str(path.relative_to(BASE_DIR)).replace("\\", "/"),
                "name": path.name,
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(raw_root.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl"}
        ]
    return {
        "root": str(dataset_root),
        "folders": [{
            "name": folder,
            "path": str(dataset_root / folder),
            "file_count": sum(1 for item in (dataset_root / folder).rglob("*") if item.is_file())
            if (dataset_root / folder).exists() else 0,
        } for folder in folders],
        "training_files": training_files,
        "supported_types": ["text", "image", "audio", "video", "multimodal"],
    }


@control_router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename or Path(filename).suffix.lower() not in {".csv", ".json", ".jsonl", ".zip"}:
        raise HTTPException(415, "Dataset must be CSV, JSON, JSONL, or ZIP.")
    destination = BASE_DIR / "datasets" / "raw"
    destination.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB}MB limit.")

    if filename.lower().endswith(".zip"):
        target = destination / f"{uuid.uuid4()}-{Path(filename).stem}"
        target.mkdir(parents=True, exist_ok=False)
        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                for member in archive.infolist():
                    member_path = Path(member.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise HTTPException(422, "ZIP dataset contains unsafe path traversal.")
                    if member.is_dir():
                        continue
                    extracted = (target / member_path).resolve()
                    if not extracted.is_relative_to(target.resolve()):
                        raise HTTPException(422, "ZIP dataset contains unsafe path traversal.")
                    extracted.parent.mkdir(parents=True, exist_ok=True)
                    if len(member.filename.encode("utf-8")) > 0:
                        extracted.write_bytes(archive.read(member))
        except zipfile.BadZipFile as exc:
            shutil.rmtree(target)
            raise HTTPException(422, "Invalid ZIP dataset.") from exc
        except HTTPException:
            shutil.rmtree(target)
            raise
        return {
            "filename": filename,
            "path": str(target.relative_to(BASE_DIR)),
            "size_bytes": len(data),
        }

    target = destination / f"{uuid.uuid4()}-{filename}"
    target.write_bytes(data)
    return {"filename": filename, "path": str(target.relative_to(BASE_DIR)), "size_bytes": len(data)}


def _mark_training_complete(run_id: str, config: dict):
    from training.train import train

    session = next(get_session())
    run = session.get(TrainingRun, run_id)
    try:
        metrics = train(
            config["epochs"],
            config["batch_size"],
            learning_rate=config["learning_rate"],
            dataset=config["dataset"],
        )
        run.status = "completed"
        run.epoch = len(metrics) if isinstance(metrics, list) else config["epochs"]
        run.metrics = metrics
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training run failed")
        run.status = "failed"
        run.metrics = {"error": str(exc)}
    finally:
        session.commit()
        session.close()


@control_router.post("/train", status_code=202)
def start_training(request: TrainingRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_session)):
    config = request.model_dump()
    if config["dataset"] != "synthetic":
        if Path(config["dataset"]).suffix.lower() not in {".csv", ".json", ".jsonl"}:
            raise HTTPException(422, "Real training accepts CSV, JSON, or JSONL files.")
        from datasets.loaders.labeled_dataset import load_labeled_dataset
        try:
            load_labeled_dataset(config["dataset"], get_model())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    run = TrainingRun(status="queued", config=config, metrics=[])
    db.add(run)
    db.commit()
    db.refresh(run)
    background_tasks.add_task(_mark_training_complete, run.id, config)
    return {"id": run.id, "status": run.status, "config": config}


@control_router.get("/training/{run_id}")
def training_status(run_id: str, db: Session = Depends(get_session)):
    run = db.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(404, "Training run not found.")
    return run


@control_router.get("/experiments")
def list_experiments(db: Session = Depends(get_session)):
    return db.query(Experiment).order_by(Experiment.timestamp.desc()).limit(50).all()


@control_router.post("/experiments", status_code=201)
def create_experiment(request: ExperimentCreateRequest, db: Session = Depends(get_session)):
    experiment = Experiment(
        name=request.name,
        config={
            "research_question": request.research_question,
            "hypothesis": request.hypothesis,
            "setup": request.setup,
        },
        results={
            "status": request.status,
            "observations": request.observations,
        },
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return experiment


@control_router.delete("/experiments/{experiment_id}")
def delete_experiment(experiment_id: str, db: Session = Depends(get_session)):
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(404, "Experiment not found.")
    db.delete(experiment)
    db.commit()
    return {"id": experiment_id, "deleted": True}


@control_router.get("/performance")
def performance(db: Session = Depends(get_session)):
    results = db.query(AnalysisResult).all()
    if not results:
        return {"runs": 0, "average_confidence": 0, "average_latency_ms": 0, "modalities": {}}
    modality_counts = {modality: 0 for modality in ("audio", "image", "text", "video", "document")}
    for result in results:
        for modality in result.available_modalities or []:
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
    return {
        "runs": len(results),
        "average_confidence": sum(item.confidence for item in results) / len(results),
        "average_latency_ms": sum(item.processing_time_ms for item in results) / len(results),
        "modalities": modality_counts,
        "model_note": "Metrics describe inference output, not ground-truth accuracy, until a labeled dataset is configured.",
    }
