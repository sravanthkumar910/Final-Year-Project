from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class AnalysisOutputSummary(BaseModel):
    prediction: str
    confidence: float
    risk_level: str
    signal_quality_index: float
    processing_time_ms: float
    modality_coverage: str
    overall_accuracy_estimate: float


class AnalysisOutputEvidence(BaseModel):
    available_modalities: list[str]
    missing_modalities: list[str]
    reliability_scores: dict[str, float]
    fusion_weights: dict[str, float]
    class_probabilities: dict[str, float]
    quality_table: list[dict[str, Any]]


class AnalysisInsight(BaseModel):
    title: str
    detail: str
    priority: str = "medium"
    category: str = "assessment"


class AnalysisOutput(BaseModel):
    status: str = Field(default="completed")
    summary: AnalysisOutputSummary
    evidence: AnalysisOutputEvidence
    insights: list[AnalysisInsight] = Field(default_factory=list)
    decision: dict[str, Any] = Field(default_factory=dict)


class AnalysisResultOut(BaseModel):
    id: str
    timestamp: datetime
    available_modalities: list[str]
    missing_modalities: list[str]
    reliability_scores: dict[str, float]
    fusion_weights: dict[str, float]
    prediction: str
    confidence: float
    class_probabilities: dict[str, float]
    modality_details: dict[str, Any]
    evaluation_summary: dict[str, Any]
    quality_table: list[dict[str, Any]]
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    processing_time_ms: float
    device: str
    encoder_backends: dict[str, str]
    model_note: str
    output: AnalysisOutput
    report_path: Optional[str] = None

    class Config:
        from_attributes = True


class HealthOut(BaseModel):
    status: str
    device: str


class ModelInfoOut(BaseModel):
    architecture: str
    proposed_components: list
    pretrained_encoders: dict
    common_embedding_dim: int
    num_parameters: int
