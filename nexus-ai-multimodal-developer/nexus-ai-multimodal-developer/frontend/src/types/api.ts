export interface QualityTableRow {
  modality: string
  reliability: number
  fusion_weight: number
  signal_quality: number
  noise_level: number
  blur_level: number
  wrong_text_risk: number
  correct_match_count: number
  status: string
}

export interface EvaluationSummary {
  overall_accuracy_estimate: number
  signal_quality_index: number
  anomaly_count: number
  estimated_correct_predictions: number
  risk_level: string
  confidence_score: number
}

export interface Recommendation {
  priority: string
  category: string
  title: string
  detail: string
}

export interface AnalysisOutputSummary {
  prediction: string
  confidence: number
  risk_level: string
  signal_quality_index: number
  processing_time_ms: number
  modality_coverage: string
  overall_accuracy_estimate: number
}

export interface AnalysisInsight {
  title: string
  detail: string
  priority: string
  category: string
}

export interface AnalysisOutput {
  status: string
  summary: AnalysisOutputSummary
  evidence: {
    available_modalities: string[]
    missing_modalities: string[]
    reliability_scores: Record<string, number>
    fusion_weights: Record<string, number>
    class_probabilities: Record<string, number>
    quality_table: QualityTableRow[]
  }
  insights: AnalysisInsight[]
  decision: Record<string, unknown>
}

export interface AnalysisResult {
  id: string
  prediction: string
  confidence: number
  class_probabilities: Record<string, number>
  available_modalities: string[]
  missing_modalities: string[]
  reliability_scores: Record<string, number>
  fusion_weights: Record<string, number>
  modality_details: Record<string, Record<string, unknown>>
  input_evidence?: Array<{ modality: string; provided: boolean; value: string | null }>
  synthesis?: {
    combined_solution?: string
    professional_narrative?: string
    llm_synthesis?: { backend: string; available: boolean }
    synthesized_facts?: string[]
  }
  evaluation_summary: EvaluationSummary
  quality_table: QualityTableRow[]
  recommendations: Recommendation[]
  output: AnalysisOutput
  overall_output?: string
  combined_solution?: string
  processing_time_ms: number
  device: string
  encoder_backends: Record<string, string>
  model_note: string
  timestamp: string
  report_path: string | null
}

export interface ModelInfo {
  architecture: string
  proposed_components: string[]
  pretrained_encoders: Record<string, string>
  common_embedding_dim: number
  num_parameters: number
}

export interface AskQueryResponse {
  query: string
  answer: string
  supporting_modalities: string[]
  confidence: number
}

export interface DatasetFolder {
  name: string
  path: string
  file_count: number
}

export interface DatasetFile {
  filename: string
  path: string
  size_bytes: number
}

export interface DatasetInventory {
  root: string
  folders: DatasetFolder[]
  supported_types: string[]
  training_files?: DatasetFile[]
}

export interface DatasetUploadResult {
  filename: string
  path: string
  size_bytes: number
}

export interface ResearchExperiment {
  id: string
  timestamp: string
  name: string
  config: {
    research_question: string
    hypothesis: string
    setup: string
  }
  results: {
    status: 'planned' | 'completed'
    observations: string
  }
}

export interface CreateExperimentPayload {
  name: string
  research_question: string
  hypothesis: string
  setup: string
  status: 'planned' | 'completed'
  observations: string
}

export interface PerformanceSummary {
  runs: number
  average_confidence: number
  average_latency_ms: number
  modalities: Record<string, number>
  model_note?: string
}

export interface TrainingConfig {
  epochs: number
  batch_size: number
  learning_rate: number
  dataset: string
}

export interface TrainingRun {
  id: string
  status: 'queued' | 'running' | 'completed' | 'failed' | string
  config: Partial<TrainingConfig>
  epoch: number
  metrics: Record<string, unknown> | unknown[] | null
}
