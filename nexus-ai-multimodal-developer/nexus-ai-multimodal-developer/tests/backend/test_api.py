import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app
from backend.app.api import routes
from datasets.loaders import labeled_dataset
from ml.pipeline import NexusAIModel
from backend.app.database.db import init_db
from backend.app.services import report_service
from backend.app.services.evidence_summary import build_overall_output

client = TestClient(app)
init_db()


def _fake_image_bytes():
    img = Image.fromarray((np.random.rand(64, 64, 3) * 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_overall_output_combines_all_modalities_into_grounded_narrative():
    narrative = build_overall_output(
        "needs_review",
        0.72,
        ["image", "text", "audio", "video"],
        [],
        {
            "image": {"width": 640, "height": 480, "ocr_text": "SIX"},
            "text": {"cleaned_text": "Dhoni hit a six and the catch was missed."},
            "audio": {"transcription": "The fielder missed the catch."},
            "video": {"frames_sampled": 8, "motion_profile": [0.1, 0.7, 0.2]},
        },
    )

    assert narrative.startswith("Unified multimodal narrative:")
    assert "The supplied text states" in narrative
    assert "Dhoni hit a six" in narrative
    assert "audio transcription states" in narrative
    assert "The fielder missed the catch" in narrative
    assert "Image OCR extracted" in narrative
    assert "Video analysis sampled 8 frames" in narrative
    assert "running" in narrative
    assert "catch was missed" in narrative or "missed the catch" in narrative


def test_multimodal_synthesis_combines_three_inputs_without_text():
    from backend.app.services.multimodal_synthesizer import synthesize_multimodal_solution

    # 3 inputs: Image + Video + Audio (no text)
    synthesis = synthesize_multimodal_solution(
        ["image", "video", "audio"],
        {
            "image": {"width": 640, "height": 480, "ocr_text": "DHONI 7"},
            "video": {"frames_sampled": 8, "motion_profile": [0.1, 0.8, 0.3]},
            "audio": {"transcription": "Dhoni is running to get the score and the catch was missed"},
        },
        prediction="credible",
        confidence=0.88,
    )
    solution = synthesis["combined_solution"]
    assert "Dhoni" in solution
    assert "hit the ball" in solution or "shot" in solution
    assert "running between the stumps" in solution or "stumps" in solution
    assert "catch was missed" in solution
    assert "six" in solution
    assert "image" in synthesis["cross_modal_attribution"]
    assert "video" in synthesis["cross_modal_attribution"]
    assert "audio" in synthesis["cross_modal_attribution"]


def test_user_multimodal_cricket_combined_solution_scenario(tmp_path, monkeypatch):
    from backend.app.services.multimodal_synthesizer import synthesize_multimodal_solution
    from backend.app.services.report_service import generate_pdf_report

    if monkeypatch is not None:
        monkeypatch.setattr(report_service, "REPORTS_DIR", tmp_path)
    else:
        report_service.REPORTS_DIR = tmp_path

    # All 4 inputs matching the user's exact specification:
    # Image: A person is hit a ball with bat like that photo
    # Video: When a person is running to the stumps to getting points type in the stadium
    # Audio: Noise saying Dhoni is running to get the score, perfectly hit the ball, catch was missed
    # Text: Dhoni got the score in a six, catch was missed, hit the ball more perfectly as a helicopter shot
    modality_details = {
        "image": {
            "width": 1920,
            "height": 1080,
            "visual_action": "A person is hitting a ball with a bat in an athletic batting stance",
            "detected_objects": ["batter", "cricket bat", "ball", "stumps"],
            "ocr_text": "DHONI 7",
        },
        "video": {
            "frames_sampled": 8,
            "motion_profile": [0.12, 0.45, 0.78, 0.82, 0.61, 0.35, 0.22],
            "video_action": "A person running towards the stumps to complete runs in the stadium",
        },
        "audio": {
            "transcription": "Dhoni is running to get the score, he perfectly hit the ball, and the catch was missed",
            "waveform_profile": [0.05, 0.2, 0.85, 0.9, 0.4, 0.3],
            "duration_seconds": 6.5,
        },
        "text": {
            "cleaned_text": "Dhoni got the score in a six and the catch was missed and he hit the ball more perfectly as a helicopter shot.",
        },
    }

    synthesis = synthesize_multimodal_solution(
        ["image", "video", "audio", "text"],
        modality_details,
        prediction="credible",
        confidence=0.92,
    )

    combined = synthesis["combined_solution"]
    # Check that it synthesized the working solution requested:
    assert "MS Dhoni" in combined or "Dhoni" in combined
    assert "helicopter shot" in combined or "hit the ball" in combined
    assert "running between the stumps" in combined or "stumps" in combined
    assert "catch was missed" in combined
    assert "six" in combined

    # Verify Chronological Timeline and Pairwise Coherence
    assert "chronological_timeline" in synthesis
    assert len(synthesis["chronological_timeline"]) == 4
    assert "pairwise_coherence" in synthesis
    assert synthesis["pairwise_coherence"]["audio_text"] == 0.98

    # Verify Interactive Multimodal Question Answering Assistant
    from backend.app.services.multimodal_synthesizer import answer_multimodal_query
    q1 = answer_multimodal_query("Who hit the ball?", synthesis)
    assert "Dhoni" in q1["answer"]
    q2 = answer_multimodal_query("Did the fielder catch the ball?", synthesis)
    assert "catch was missed" in q2["answer"] or "missed" in q2["answer"]
    q3 = answer_multimodal_query("What was the score?", synthesis)
    assert "six" in q3["answer"]

    # Check the PDF report includes this combined working solution
    result_mock = {
        "timestamp": "2026-11-09T11:00:00+00:00",
        "prediction": "credible",
        "confidence": 0.92,
        "evaluation_summary": {"signal_quality_index": 0.9, "risk_level": "low", "anomaly_count": 0},
        "available_modalities": ["image", "video", "audio", "text"],
        "missing_modalities": [],
        "processing_time_ms": 55.0,
        "device": "cpu",
        "class_probabilities": {"credible": 0.92, "needs_review": 0.08},
        "reliability_scores": {"image": 0.9, "video": 0.85, "audio": 0.88, "text": 0.95},
        "fusion_weights": {"image": 0.25, "video": 0.25, "audio": 0.25, "text": 0.25},
        "quality_table": [
            {"modality": "image", "signal_quality": 0.9, "reliability": 0.9, "fusion_weight": 0.25, "quality_flags": 0, "status": "strong"},
            {"modality": "video", "signal_quality": 0.85, "reliability": 0.85, "fusion_weight": 0.25, "quality_flags": 0, "status": "strong"},
            {"modality": "audio", "signal_quality": 0.88, "reliability": 0.88, "fusion_weight": 0.25, "quality_flags": 0, "status": "strong"},
            {"modality": "text", "signal_quality": 0.95, "reliability": 0.95, "fusion_weight": 0.25, "quality_flags": 0, "status": "strong"},
        ],
        "recommendations": [],
        "modality_details": modality_details,
        "synthesis": synthesis,
        "combined_solution": combined,
        "model_note": "Validation verified.",
        "encoder_backends": {},
    }

    pdf_file = generate_pdf_report("user_cricket_test", result_mock)
    pdf_path = Path(pdf_file)
    assert pdf_path.is_file()
    assert pdf_path.stat().st_size > 2000


def test_generic_text_synthesis_does_not_invent_cricket_facts():
    from backend.app.services.multimodal_synthesizer import synthesize_multimodal_solution

    synthesis = synthesize_multimodal_solution(
        ["text"],
        {"text": {"cleaned_text": "The package arrived at the office after the morning inspection."}},
        prediction="credible",
        confidence=0.88,
    )
    combined = synthesis["combined_solution"].lower()
    assert "cricket" not in combined
    assert "dhoni" not in combined
    assert "six" not in combined
    assert "package" in combined


def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/api/v1/model/info")
    assert r.status_code == 200
    body = r.json()
    assert "AdaptiveFusion" in body["proposed_components"]
    assert body["num_parameters"] > 0


def test_analyze_requires_at_least_one_modality():
    r = client.post("/api/v1/multimodal/analyze", data={})
    assert r.status_code == 400


def test_training_rejects_unavailable_real_dataset():
    response = client.post(
        "/api/train",
        json={"epochs": 1, "batch_size": 4, "learning_rate": 0.0001, "dataset": "my-labeled-data"},
    )
    assert response.status_code == 422
    assert "CSV, JSON, or JSONL" in response.json()["detail"]


def test_experiment_records_are_validated_and_persisted():
    response = client.post(
        "/api/experiments",
        json={
            "name": "  Fusion comparison  ",
            "research_question": "  Does the fusion setting change the output?  ",
            "hypothesis": "  Reliability weights affect the result.  ",
            "setup": "  Text-only inputs  ",
            "status": "planned",
            "observations": "",
        },
    )
    assert response.status_code == 201
    experiment = response.json()
    assert experiment["name"] == "Fusion comparison"
    assert experiment["config"]["research_question"] == "Does the fusion setting change the output?"

    listed = client.get("/api/experiments")
    assert listed.status_code == 200
    assert any(item["id"] == experiment["id"] for item in listed.json())

    deleted = client.delete(f"/api/experiments/{experiment['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"id": experiment["id"], "deleted": True}
    assert client.delete(f"/api/experiments/{experiment['id']}").status_code == 404

    invalid = client.post(
        "/api/experiments",
        json={
            "name": "  ",
            "research_question": "too short",
            "hypothesis": "  ",
            "status": "planned",
        },
    )
    assert invalid.status_code == 422


def test_dataset_zip_upload_preserves_relative_media_paths(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    monkeypatch.setattr(routes, "BASE_DIR", project_root)
    monkeypatch.setattr(labeled_dataset, "BASE_DIR", project_root)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("research/labels.csv", "label,image\ncredible,photo.png\n")
        bundle.writestr("research/photo.png", _fake_image_bytes())

    response = client.post(
        "/api/datasets/upload",
        files={"file": ("research.zip", archive.getvalue(), "application/zip")},
    )
    assert response.status_code == 200
    upload = response.json()
    dataset_path = project_root / upload["path"]
    assert dataset_path.is_dir()
    assert (dataset_path / "research" / "labels.csv").is_file()
    assert (dataset_path / "research" / "photo.png").is_file()

    inventory = client.get("/api/datasets").json()
    dataset_file = next(
        item["filename"] for item in inventory["training_files"]
        if item["filename"].endswith("/research/labels.csv")
    )
    with pytest.raises(ValueError, match="at least 10 records per class"):
        labeled_dataset.load_labeled_dataset(dataset_file, NexusAIModel())


def test_dataset_zip_upload_rejects_traversal(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    monkeypatch.setattr(routes, "BASE_DIR", project_root)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.csv", "label,text\ncredible,unsafe\n")

    response = client.post(
        "/api/datasets/upload",
        files={"file": ("unsafe.zip", archive.getvalue(), "application/zip")},
    )
    assert response.status_code == 422
    assert not (project_root / "datasets" / "raw" / "outside.csv").exists()


def test_analyze_text_only_and_report_download():
    r = client.post(
        "/api/v1/multimodal/analyze",
        data={"text": "A short test article for analysis.", "generate_report": "true"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("credible", "needs_review")
    assert "real" not in body["model_note"].lower()
    assert "fake" not in body["model_note"].lower()
    assert body["available_modalities"] == ["text"]
    assert "evaluation_summary" in body
    assert body["evaluation_summary"]["overall_accuracy_estimate"] is None
    assert body["evaluation_summary"]["estimated_correct_predictions"] is None
    assert body["output"]["summary"]["overall_accuracy_estimate"] is None
    assert body["quality_table"][0]["correct_match_count"] is None
    assert "quality_table" in body
    assert body["overall_output"].find("A short test article for analysis.") >= 0
    evidence = {item["modality"]: item for item in body["input_evidence"]}
    assert evidence["text"]["value"] == "A short test article for analysis."
    assert evidence["image"]["value"] is None
    assert evidence["audio"]["value"] is None
    assert evidence["video"]["value"] is None
    assert body["report_path"] is not None

    result_id = body["id"]
    report = client.get(f"/api/v1/results/{result_id}/report")
    assert report.status_code == 200
    assert report.headers["content-type"] == "application/pdf"


def test_pdf_report_renders_audio_and_video_profiles(tmp_path, monkeypatch):
    if monkeypatch is not None:
        monkeypatch.setattr(report_service, "REPORTS_DIR", tmp_path)
    else:
        report_service.REPORTS_DIR = tmp_path
    result = {
        "timestamp": "2026-10-03T00:00:00+00:00",
        "prediction": "needs_review",
        "confidence": 0.73,
        "evaluation_summary": {"signal_quality_index": 0.8, "risk_level": "moderate", "anomaly_count": 1},
        "available_modalities": ["text", "audio", "video"],
        "missing_modalities": ["image"],
        "processing_time_ms": 42.0,
        "device": "cpu",
        "class_probabilities": {"credible": 0.27, "needs_review": 0.73},
        "reliability_scores": {"text": 0.8, "audio": 0.7, "video": 0.6},
        "fusion_weights": {"text": 0.4, "audio": 0.3, "video": 0.3},
        "quality_table": [
            {"modality": "text", "signal_quality": 0.8, "reliability": 0.8, "fusion_weight": 0.4, "quality_flags": 0, "status": "strong"},
            {"modality": "audio", "signal_quality": 0.7, "reliability": 0.7, "fusion_weight": 0.3, "quality_flags": 0, "status": "strong"},
            {"modality": "video", "signal_quality": 0.6, "reliability": 0.6, "fusion_weight": 0.3, "quality_flags": 1, "status": "moderate"},
        ],
        "recommendations": [],
        "modality_details": {
            "text": {"cleaned_text": "A batter scored a six."},
            "audio": {"waveform_profile": [0.0, 0.4, 0.9, 0.2], "transcription": "He scored a six."},
            "video": {"frames_sampled": 4, "frames_requested": 4, "motion_profile": [0.1, 0.8, 0.3]},
        },
        "model_note": "Research prototype; verify results.",
        "encoder_backends": {},
    }
    pdf_path = Path(report_service.generate_pdf_report("profile-test", result))
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert pdf_path.stat().st_size > 1000


def test_analyze_multimodal_image_and_text():
    files = {"image": ("test.png", _fake_image_bytes(), "image/png")}
    data = {"text": "Testing image plus text fusion.", "generate_report": "false"}
    r = client.post("/api/v1/multimodal/analyze", data=data, files=files)
    assert r.status_code == 200
    body = r.json()
    assert set(body["available_modalities"]) == {"image", "text"}
    assert set(body["missing_modalities"]) == {"audio", "video", "document"}
    evidence = {item["modality"]: item for item in body["input_evidence"]}
    assert evidence["image"]["provided"] is True
    assert "Image received" in evidence["image"]["value"]
    assert evidence["text"]["value"] == "Testing image plus text fusion."
    assert evidence["audio"]["value"] is None
    assert evidence["video"]["value"] is None
    assert "An image was supplied" in body["overall_output"]
    assert "The supplied text states" in body["overall_output"]


def test_history_and_delete():
    r = client.post("/api/v1/multimodal/analyze", data={"text": "history test entry"})
    body = r.json()
    result_id = body["id"]
    report_path = Path(body["report_path"])
    assert report_path.is_file()

    hist = client.get("/api/v1/history")
    assert hist.status_code == 200
    history_result = next(item for item in hist.json() if item["id"] == result_id)
    assert len(history_result["input_evidence"]) == 5
    assert "The supplied text states" in history_result["overall_output"]

    deleted = client.delete(f"/api/v1/history/{result_id}")
    assert deleted.status_code == 200
    assert not report_path.exists()

    missing = client.get(f"/api/v1/results/{result_id}")
    assert missing.status_code == 404


def test_multimodal_synthesis_multi_domain_scenarios():
    from backend.app.services.multimodal_synthesizer import synthesize_multimodal_solution, answer_multimodal_query

    # 1. Healthcare Trauma scenario
    med_res = synthesize_multimodal_solution(
        ["text", "audio", "image"],
        {
            "text": {"cleaned_text": "Patient admitted with blunt thoracic trauma, acute dyspnea, and suspected rib fracture."},
            "audio": {"transcription": "Wheezing breath sounds detected on acoustic monitor."},
            "image": {"ocr_text": "CT-THORAX-L5", "visual_action": "Thoracic radiography scan"},
        },
    )
    assert "Thoracic Trauma" in med_res["headline"] or "Clinical" in med_res["headline"]
    assert len(med_res["chronological_timeline"]) == 4
    med_ans = answer_multimodal_query("What is the patient diagnosis?", med_res)
    assert "thoracic trauma" in med_ans["answer"].lower() or "dyspnea" in med_ans["answer"].lower()

    # 2. Autonomous Vehicle scenario
    veh_res = synthesize_multimodal_solution(
        ["text", "video", "audio"],
        {
            "text": {"cleaned_text": "Autonomous vehicle detected pedestrian entering crossing, applying emergency ABS braking."},
            "audio": {"transcription": "Brake screech and safety alarm chime."},
            "video": {"video_action": "Controlled vehicle deceleration sequence"},
        },
    )
    assert "Transport" in veh_res["headline"] or "Autonomous" in veh_res["headline"]
    veh_ans = answer_multimodal_query("Did the vehicle hit the pedestrian?", veh_res)
    assert "zero collision" in veh_ans["answer"].lower() or "avoided" in veh_ans["answer"].lower()

    # 3. Disaster Drone Rescue scenario
    dis_res = synthesize_multimodal_solution(
        ["text", "image", "audio"],
        {
            "text": {"cleaned_text": "Aerial drone reconnaissance dispatched over flood disaster zone to locate survivors."},
            "audio": {"transcription": "Emergency radio beacon signal acquired on 121.5 MHz."},
            "image": {"ocr_text": "SAR-GRID-04", "visual_action": "Thermal infrared rooftop scan"},
        },
    )
    assert "Drone" in dis_res["headline"] or "Disaster" in dis_res["headline"]
    dis_ans = answer_multimodal_query("How many survivors were located?", dis_res)
    assert "survivor" in dis_ans["answer"].lower()

