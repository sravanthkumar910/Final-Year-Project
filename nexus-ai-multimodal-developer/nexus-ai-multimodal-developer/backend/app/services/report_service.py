"""
Report Service
================
THIS IS THE "SAVE ANALYSIS AS A DOWNLOADABLE DOCUMENT" FEATURE.

Every time /api/v1/multimodal/analyze (or any single-modality endpoint)
runs, the caller can request `generate_report=true`. This service then
builds a real PDF file on disk under REPORTS_DIR containing:
  - prediction + confidence
  - per-class probabilities
  - reliability scores per modality (with a simple bar visualization)
  - fusion weights per modality
  - OCR text / transcription / detected objects if present
  - input evidence table and the grounded combined output
  - audio waveform envelope and video frame-change profile when available
  - available vs missing modalities
  - processing time, device, encoder backends, timestamp

The file is stored under reports/<analysis_id>.pdf and exposed via
GET /api/v1/results/{id}/report for the frontend's "Download Report" button.
"""
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
)

from backend.app.core.config import REPORTS_DIR

styles = getSampleStyleSheet()
title_style = ParagraphStyle("TitleNexus", parent=styles["Title"], textColor=colors.HexColor("#1f2937"))
h2_style = ParagraphStyle("H2Nexus", parent=styles["Heading2"], textColor=colors.HexColor("#374151"))
body_style = styles["BodyText"]
small_style = ParagraphStyle("SmallNexus", parent=body_style, fontSize=8, leading=10)
recommendation_style = ParagraphStyle("RecommendationNexus", parent=body_style, fontSize=9, leading=12)


def _bar(value: float, width_chars: int = 20) -> str:
    # ASCII-only so it renders correctly under reportlab's default Helvetica font
    filled = int(round(value * width_chars))
    return "#" * filled + "-" * (width_chars - filled)


def _chart(title: str, values: dict, maximum: float = 1.0) -> Drawing:
    drawing = Drawing(460, 190)
    chart = VerticalBarChart()
    chart.x = 44
    chart.y = 35
    chart.height = 125
    chart.width = 390
    chart.data = [list(values.values()) or [0]]
    chart.categoryAxis.categoryNames = [str(label).capitalize() for label in values] or ["None"]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = maximum
    chart.valueAxis.valueStep = maximum / 4
    chart.valueAxis.labels.fontSize = 7
    chart.categoryAxis.labels.fontSize = 8
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.labels.dy = -8
    chart.bars[0].fillColor = colors.HexColor("#e59a70")
    chart.bars[0].strokeColor = colors.HexColor("#e59a70")
    chart.barWidth = 22
    chart.groupSpacing = 20
    drawing.add(chart)
    drawing.add(String(0, 178, title, fontSize=10, fillColor=colors.HexColor("#374151")))
    return drawing


def _profile_chart(title: str, values: list, value_label: str) -> Drawing:
    drawing = Drawing(460, 155)
    drawing.add(String(0, 138, title, fontSize=10, fillColor=colors.HexColor("#374151")))
    left, bottom, width, height = 38, 28, 395, 90
    drawing.add(Line(left, bottom, left, bottom + height, strokeColor=colors.HexColor("#9ca3af")))
    drawing.add(Line(left, bottom, left + width, bottom, strokeColor=colors.HexColor("#9ca3af")))
    drawing.add(String(left, 8, "Sample sequence", fontSize=7, fillColor=colors.HexColor("#6b7280")))
    drawing.add(String(0, bottom + height - 2, value_label, fontSize=7, fillColor=colors.HexColor("#6b7280")))

    points = []
    for value in values:
        try:
            points.append(max(0.0, min(1.0, float(value))))
        except (TypeError, ValueError):
            continue
    if len(points) == 1:
        x = left + width / 2
        y = bottom + points[0] * height
        drawing.add(Line(x - 2, y, x + 2, y, strokeColor=colors.HexColor("#e59a70"), strokeWidth=2))
    else:
        for index, (start, end) in enumerate(zip(points, points[1:])):
            x1 = left + width * index / (len(points) - 1)
            x2 = left + width * (index + 1) / (len(points) - 1)
            y1 = bottom + start * height
            y2 = bottom + end * height
            drawing.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor("#e59a70"), strokeWidth=1.5))
    return drawing


def _paragraph(value, style=body_style) -> Paragraph:
    return Paragraph(escape(str(value or "")) or "—", style)


def _evidence_rows(result: dict) -> list:
    details = result.get("modality_details") or {}
    supplied = result.get("input_evidence") or []
    supplied_by_modality = {
        row.get("modality"): row.get("value")
        for row in supplied
        if isinstance(row, dict) and row.get("modality")
    }
    rows = [["Modality", "Input supplied", "Extracted evidence"]]
    evidence_keys = {
        "text": ("cleaned_text", "text"),
        "image": ("ocr_text", "visual_action", "detected_objects"),
        "audio": ("transcription",),
        "video": ("video_action",),
    }
    for modality in ("text", "image", "audio", "video"):
        item = details.get(modality) or {}
        if modality not in result.get("available_modalities", []) and modality not in supplied_by_modality:
            continue
        extracted = []
        for key in evidence_keys[modality]:
            value = item.get(key)
            if value not in (None, "", []):
                extracted.append(", ".join(map(str, value)) if isinstance(value, list) else str(value))
        if modality == "video" and item.get("frames_sampled") is not None:
            extracted.append(f"{item['frames_sampled']} frames sampled")
        if modality == "audio" and item.get("duration_seconds") is not None:
            extracted.append(f"{item['duration_seconds']} seconds")
        input_value = supplied_by_modality.get(modality)
        if input_value is None:
            input_value = "Provided" if modality in result.get("available_modalities", []) else "Not provided"
        rows.append([
            _paragraph(modality.capitalize(), small_style),
            _paragraph(input_value, small_style),
            _paragraph("; ".join(extracted) or "No text evidence extracted", small_style),
        ])
    return rows


def _table(data, widths, header=True):
    table = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
    table.setStyle(TableStyle(commands))
    return table


def generate_pdf_report(analysis_id: str, result: dict) -> str:
    """result: the same dict structure returned by run_multimodal_analysis(),
    plus 'timestamp' (str). Writes reports/<analysis_id>.pdf and returns its path."""
    path = Path(REPORTS_DIR) / f"{analysis_id}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm)
    story = []

    story.append(Paragraph("NEXUS AI Multimodal Analysis Report", title_style))
    story.append(Paragraph(f"Analysis ID: {analysis_id}", body_style))
    story.append(Paragraph(f"Timestamp: {result.get('timestamp', '')}", body_style))
    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#e5e7eb")))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Prediction Summary", h2_style))
    evaluation = result.get("evaluation_summary", {})
    summary_data = [
        ["Metric", "Value"],
        ["Prediction", str(result.get("prediction", "unknown"))],
        ["Confidence", f"{result.get('confidence', 0) * 100:.2f}%"],
        ["Signal quality index", f"{evaluation.get('signal_quality_index', 0) * 100:.1f}%"],
        ["Risk level", str(evaluation.get("risk_level", "unknown")).capitalize()],
        ["Anomalies detected", str(evaluation.get("anomaly_count", 0))],
        ["Available modalities", ", ".join(result.get("available_modalities", [])) or "none"],
        ["Missing modalities", ", ".join(result.get("missing_modalities", [])) or "none"],
        ["Processing time", f"{result.get('processing_time_ms', 0)} ms"],
        ["Device", result.get("device", "unknown")],
    ]
    story.append(_table(summary_data, [6 * cm, 9 * cm]))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Class Probabilities", h2_style))
    probability_data = [["Class", "Probability", "Visual scale"]]
    class_probabilities = result.get("class_probabilities") or {}
    for cls, prob in class_probabilities.items():
        probability_data.append([str(cls), f"{prob * 100:.1f}%", _bar(prob)])
    story.append(_table(probability_data, [4 * cm, 4 * cm, 7 * cm]))
    story.append(_chart("Class probability distribution", class_probabilities))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Modality Reliability Scores", h2_style))
    reliability_data = [["Modality", "Reliability", "Status"]]
    for row in result.get("quality_table", []):
        reliability_data.append([
            str(row.get("modality", "unknown")),
            f"{row.get('reliability', 0) * 100:.1f}%",
            str(row.get("status", "unknown")).capitalize(),
        ])
    story.append(_table(reliability_data, [5 * cm, 5 * cm, 5 * cm]))
    story.append(_chart("Reliability by modality", result.get("reliability_scores") or {}))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Adaptive Fusion Weights", h2_style))
    fusion_data = [["Modality", "Fusion weight", "Contribution"]]
    fusion_weights = result.get("fusion_weights") or {}
    for mod, weight in fusion_weights.items():
        fusion_data.append([str(mod), f"{weight * 100:.1f}%", _bar(weight)])
    story.append(_table(fusion_data, [5 * cm, 4 * cm, 6 * cm]))
    story.append(_chart("Adaptive fusion contribution", fusion_weights))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Quality Audit", h2_style))
    quality_data = [["Modality", "Signal", "Noise", "Blur", "Text risk", "Matches"]]
    for row in result.get("quality_table", []):
        quality_data.append([
            str(row.get("modality", "unknown")),
            f"{row.get('signal_quality', 0) * 100:.1f}%",
            f"{row.get('noise_level', 0) * 100:.1f}%",
            f"{row.get('blur_level', 0) * 100:.1f}%",
            f"{row.get('wrong_text_risk', 0) * 100:.1f}%",
            str(row.get("correct_match_count", "—")),
        ])
    story.append(_table(quality_data, [3 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2 * cm]))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Input and Extracted Evidence", h2_style))
    story.append(_table(_evidence_rows(result), [3 * cm, 5 * cm, 7 * cm]))
    synthesis = result.get("synthesis") or {}
    combined_output = (
        synthesis.get("professional_narrative")
        or result.get("overall_output")
        or result.get("combined_solution")
        or synthesis.get("combined_solution")
        or "No combined narrative was produced for this analysis."
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("Combined output", h2_style))
    story.append(_paragraph(combined_output))
    story.append(Spacer(1, 16))

    modality_details = result.get("modality_details") or {}
    audio_profile = (modality_details.get("audio") or {}).get("waveform_profile") or []
    video_profile = (modality_details.get("video") or {}).get("motion_profile") or []
    if audio_profile:
        story.append(_profile_chart("Audio waveform envelope", audio_profile, "Amplitude"))
    if video_profile:
        story.append(_profile_chart("Video frame-change timeline", video_profile, "Frame change"))
    if audio_profile or video_profile:
        story.append(Spacer(1, 16))

    story.append(Paragraph("Recommended Next Actions", h2_style))
    recommendations = result.get("recommendations", [])
    if recommendations:
        recommendation_data = [["Priority", "Category", "Recommendation", "Why it matters"]]
        for item in recommendations:
            recommendation_data.append([
                str(item.get("priority", "info")).capitalize(),
                str(item.get("category", "General")),
                Paragraph(escape(str(item.get("title", "Review result"))), recommendation_style),
                Paragraph(escape(str(item.get("detail", ""))), recommendation_style),
            ])
        story.append(_table(recommendation_data, [2.2 * cm, 3 * cm, 4.2 * cm, 5.6 * cm]))
    else:
        story.append(Paragraph("No additional recommendations were generated for this run.", body_style))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Modality Details", h2_style))
    for mod, details in modality_details.items():
        story.append(Paragraph(f"<b>{escape(str(mod))}</b>", body_style))
        for k, v in details.items():
            if v not in (None, "", []):
                story.append(Paragraph(f"&nbsp;&nbsp;&nbsp;&nbsp;{escape(str(k))}: {escape(str(v))}", small_style))
    story.append(Spacer(1, 16))

    story.append(HRFlowable(width="100%", color=colors.HexColor("#e5e7eb")))
    story.append(Spacer(1, 8))
    story.append(Paragraph(escape(str(result.get("model_note", ""))), ParagraphStyle(
        "Note", parent=body_style, textColor=colors.HexColor("#6b7280"), fontSize=8,
    )))

    doc.build(story)
    return str(path)
