import axios from 'axios'
import type { AnalysisResult, AskQueryResponse, CreateExperimentPayload, DatasetInventory, DatasetUploadResult, ModelInfo, PerformanceSummary, ResearchExperiment, TrainingRun } from '../types/api'

const API_BASE = ((import.meta as any).env?.VITE_API_BASE_URL || '').replace(/\/+$/, '')

const client = axios.create({ baseURL: `${API_BASE}/api/v1` })
const controlClient = axios.create({ baseURL: `${API_BASE}/api` })

export async function analyzeMultimodal(params: {
  image?: File | null
  text?: string
  audio?: File | null
  video?: File | null
  document?: File | null
  generateReport?: boolean
}): Promise<AnalysisResult> {
  const form = new FormData()
  if (params.image) form.append('image', params.image)
  if (params.text && params.text.trim()) form.append('text', params.text)
  if (params.audio) form.append('audio', params.audio)
  if (params.video) form.append('video', params.video)
  if (params.document) form.append('document', params.document)
  form.append('generate_report', String(params.generateReport ?? true))

  const { data } = await client.post<AnalysisResult>('/multimodal/analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function fetchHistory(limit = 20): Promise<AnalysisResult[]> {
  const { data } = await client.get<AnalysisResult[]>('/history', { params: { limit } })
  return data
}

export async function fetchModelInfo(): Promise<ModelInfo> {
  const { data } = await client.get<ModelInfo>('/model/info')
  return data
}

export async function fetchHealth(): Promise<{ status: string; device: string }> {
  const { data } = await client.get<{ status: string; device: string }>('/health')
  return data
}

export async function fetchLLMStatus(): Promise<{
  available: boolean
  configured: boolean
  backend: string
  model: string
  provider_name: string
  supported_models: string[]
  note: string
}> {
  const { data } = await client.get('/llm/status')
  return data
}

export async function configureLLM(payload: {
  backend: string
  model?: string
  api_key?: string
  base_url?: string
}): Promise<any> {
  const { data } = await client.post('/llm/configure', payload)
  return data
}

export async function enhanceText(text: string): Promise<{
  cleaned_text: string
  original_text: string
  keywords: string[]
  entities: Record<string, unknown>
  llm_correction: { llm_corrected: boolean; corrections_made: boolean }
}> {
  const { data } = await client.post('/text/enhance', { text })
  return data
}

export async function fetchModels(): Promise<Record<string, unknown>[]> {
  const { data } = await controlClient.get<Record<string, unknown>[]>('/models')
  return data
}

export async function fetchDatasets(): Promise<DatasetInventory> {
  const { data } = await controlClient.get<DatasetInventory>('/datasets')
  return data
}

export async function uploadDataset(file: File): Promise<DatasetUploadResult> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await controlClient.post<DatasetUploadResult>('/datasets/upload', form)
  return data
}

export async function fetchPerformance(): Promise<PerformanceSummary> {
  const { data } = await controlClient.get<PerformanceSummary>('/performance')
  return data
}

export async function fetchExperiments(): Promise<ResearchExperiment[]> {
  const { data } = await controlClient.get<ResearchExperiment[]>('/experiments')
  return data
}

export async function createExperiment(payload: CreateExperimentPayload): Promise<ResearchExperiment> {
  const { data } = await controlClient.post<ResearchExperiment>('/experiments', payload)
  return data
}

export async function deleteExperiment(id: string): Promise<void> {
  await controlClient.delete(`/experiments/${id}`)
}

export async function startTraining(config: { epochs: number; batch_size: number; learning_rate: number; dataset: string }): Promise<TrainingRun> {
  const { data } = await controlClient.post<TrainingRun>('/train', config)
  return data
}

export async function fetchTrainingStatus(id: string): Promise<TrainingRun> {
  const { data } = await controlClient.get<TrainingRun>(`/training/${id}`)
  return data
}

export function reportDownloadUrl(id: string): string {
  return `${API_BASE}/api/v1/results/${id}/report`
}

export function reportTxtDownloadUrl(id: string): string {
  return `${API_BASE}/api/v1/results/${id}/export/txt`
}

export function reportJsonDownloadUrl(id: string): string {
  return `${API_BASE}/api/v1/results/${id}/export/json`
}

export async function deleteResult(id: string): Promise<void> {
  await client.delete(`/history/${id}`)
}

export async function askMultimodalQuestion(resultId: string, query: string): Promise<AskQueryResponse> {
  const { data } = await client.post<AskQueryResponse>(`/results/${resultId}/ask`, { query })
  return data
}

export interface SampleScenario {
  id: string
  title: string
  description: string
  preset_text: string
  folder: string
  files: Array<{
    name: string
    size_bytes: number
    extension: string
    url: string
  }>
}

export async function fetchSampleManifest(): Promise<SampleScenario[]> {
  const { data } = await client.get<SampleScenario[]>('/samples/manifest')
  return data
}

export async function fetchSampleFile(url: string, filename: string): Promise<File> {
  const targetUrl = url.startsWith('http') ? url : `${API_BASE}${url}`
  const resp = await axios.get(targetUrl, { responseType: 'blob' })
  const contentType = resp.headers['content-type']
  return new File([resp.data], filename, {
    ...(typeof contentType === 'string' ? { type: contentType } : {}),
  })
}
