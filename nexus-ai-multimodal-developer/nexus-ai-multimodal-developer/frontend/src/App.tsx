import { useEffect, useState } from 'react'
import { BrowserRouter, Link, Route, Routes, useLocation } from 'react-router-dom'
import { analyzeMultimodal, fetchHealth, fetchHistory, fetchLLMStatus, fetchModelInfo } from './api/client'
import DatasetPage from './components/DatasetPage'
import ExperimentsPage from './components/ExperimentsPage'
import HistoryList from './components/HistoryList'
import LLMConfigModal from './components/LLMConfigModal'
import PerformancePage from './components/PerformancePage'
import ResultsPanel from './components/ResultsPanel'
import TrainingPage from './components/TrainingPage'
import UploadCenter from './components/UploadCenter'
import type { AnalysisResult, ModelInfo } from './types/api'

export default function App() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <AppShell />
    </BrowserRouter>
  )
}

function AppShell() {
  const location = useLocation()
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [history, setHistory] = useState<AnalysisResult[]>([])
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null)
  const [apiHealth, setApiHealth] = useState<{ status: string; device: string } | null>(null)
  const [llmStatus, setLlmStatus] = useState<Awaited<ReturnType<typeof fetchLLMStatus>> | null>(null)
  const [llmModalOpen, setLlmModalOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refreshHistory = () => fetchHistory().then(setHistory).catch(() => {
    setError('Could not refresh analysis history. Check that the backend is running.')
  })

  useEffect(() => {
    let active = true
    fetchHistory().then((items) => { if (active) setHistory(items) }).catch(() => {
      if (active) setError('Could not load analysis history. Check that the backend is running.')
    })
    fetchHealth().then((health) => { if (active) setApiHealth(health) }).catch(() => {
      if (active) setApiHealth({ status: 'offline', device: 'unavailable' })
    })
    fetchModelInfo().then((info) => { if (active) setModelInfo(info) }).catch(() => {})
    fetchLLMStatus().then((status) => { if (active) setLlmStatus(status) }).catch(() => {})
    return () => { active = false }
  }, [])

  async function handleAnalyze(params: {
    image?: File | null
    text?: string
    audio?: File | null
    video?: File | null
    document?: File | null
  }) {
    setLoading(true)
    setError(null)
    try {
      const res = await analyzeMultimodal({ ...params, generateReport: true })
      setResult(res)
      refreshHistory()
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? 'Analysis failed. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen app-shell">
      <header className="topbar">
        <Link className="brand-lockup" to="/landing" aria-label="NEXUS AI project introduction">
          <div className="brand-mark">N</div>
          <div>
            <p className="eyebrow">Research workspace / 01</p>
            <h1>NEXUS <span>Multimodal AI</span></h1>
          </div>
        </Link>
        <nav className="main-nav" aria-label="Main navigation">
          <Link className={location.pathname === '/' ? 'active' : ''} to="/">Workspace</Link>
          <Link className={location.pathname === '/overview' ? 'active' : ''} to="/overview">Overview</Link>
          <Link className={location.pathname === '/methodology' ? 'active' : ''} to="/methodology">Methodology</Link>
          <Link className={location.pathname === '/performance' ? 'active' : ''} to="/performance">Performance</Link>
          <Link className={location.pathname === '/training' ? 'active' : ''} to="/training">Training</Link>
          <Link className={location.pathname === '/datasets' ? 'active' : ''} to="/datasets">Datasets</Link>
          <Link className={location.pathname === '/experiments' ? 'active' : ''} to="/experiments">Experiments</Link>
          <Link className={location.pathname === '/settings' ? 'active' : ''} to="/settings">Settings</Link>
        </nav>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <button
            type="button"
            onClick={() => setLlmModalOpen(true)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.45rem',
              background: llmStatus?.configured ? 'rgba(16, 185, 129, 0.12)' : 'rgba(240, 166, 122, 0.12)',
              border: `1px solid ${llmStatus?.configured ? 'rgba(16, 185, 129, 0.35)' : 'rgba(240, 166, 122, 0.35)'}`,
              color: llmStatus?.configured ? '#86efac' : '#f0a67a',
              borderRadius: '4px',
              padding: '0.35rem 0.65rem',
              fontSize: '0.75rem',
              cursor: 'pointer',
              fontWeight: 600,
            }}
            title="Configure LLM backend provider (Gemini, OpenAI, Ollama, Fallback)"
          >
            <span>🤖</span>
            <span>{llmStatus?.provider_name ? `${llmStatus.provider_name}` : 'LLM Engine'}</span>
            <span style={{ fontSize: '0.65rem', opacity: 0.7 }}>⚙</span>
          </button>
          <div className="model-status">
            <span className={`status-dot ${apiHealth?.status === 'offline' ? 'status-dot-offline' : ''}`} />
            <span>{apiHealth?.status === 'ok' ? 'API online' : apiHealth?.status === 'offline' ? 'API offline' : 'Connecting to API'}</span>
            {modelInfo && <strong>{modelInfo.common_embedding_dim}D</strong>}
          </div>
        </div>
      </header>

      <LLMConfigModal
        isOpen={llmModalOpen}
        onClose={() => setLlmModalOpen(false)}
        onConfigChanged={setLlmStatus}
      />

      <Routes>
        <Route path="/" element={<Workspace result={result} history={history} modelInfo={modelInfo} loading={loading} error={error} setResult={setResult} handleAnalyze={handleAnalyze} />} />
        <Route path="/overview" element={<OverviewPage history={history} modelInfo={modelInfo} />} />
        <Route path="/methodology" element={<MethodologyPage modelInfo={modelInfo} />} />
        <Route path="/landing" element={<LandingPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/performance" element={<PerformancePage />} />
        <Route path="/datasets" element={<DatasetPage />} />
        <Route path="/experiments" element={<ExperimentsPage />} />
        <Route path="/settings" element={<SettingsPage apiHealth={apiHealth} modelInfo={modelInfo} llmStatus={llmStatus} onConfigureLLM={() => setLlmModalOpen(true)} />} />
        <Route path="/training" element={<TrainingPage />} />
      </Routes>
      <footer className="site-footer">
        <span>NEXUS AI / B.Tech Final Year Project</span>
        <span>Multimodal intelligence research workspace</span>
        <span>2026</span>
      </footer>
    </div>
  )
}

function Workspace({
  result, history, modelInfo, loading, error, setResult, handleAnalyze,
}: {
  result: AnalysisResult | null
  history: AnalysisResult[]
  modelInfo: ModelInfo | null
  loading: boolean
  error: string | null
  setResult: (result: AnalysisResult) => void
  handleAnalyze: (params: { image?: File | null; text?: string; audio?: File | null; video?: File | null; document?: File | null }) => void
}) {
  return (
    <main className="workspace">
        <section className="intro-row">
          <div>
            <p className="eyebrow accent-label">MULTIMODAL INTELLIGENCE LAB</p>
            <h2>Understand the signal<br /><em>between the inputs.</em></h2>
            <p className="intro-copy">Combine image, text, audio, video, and document datasets to inspect how each modality contributes to one reliable prediction.</p>
            <div className="signal-summary-row">
              <span>Image</span>
              <span>Text</span>
              <span>Audio</span>
              <span>Video</span>
              <span>Document</span>
              <span>Fusion</span>
            </div>
          </div>
          <div className="model-card">
            <span className="card-kicker">ACTIVE ARCHITECTURE</span>
            <strong>{modelInfo?.architecture ?? 'Nexus Multimodal Transformer'}</strong>
            <span>{modelInfo ? `${modelInfo.num_parameters.toLocaleString()} parameters` : 'Loading model metadata...'}</span>
          </div>
        </section>

        <div className="dashboard-grid">
        <div className="left-column">
          <UploadCenter onAnalyze={handleAnalyze} loading={loading} />
          {error && (
            <div className="error-banner">
              {error}
            </div>
          )}
          <div className="history-section">
            <div className="section-heading"><span>Recent analyses</span><small>{history.length} runs</small></div>
            <HistoryList items={history} onSelect={setResult} />
          </div>
        </div>

        <div className="right-column">
          {result ? (
            <ResultsPanel result={result} />
          ) : (
            <div className="empty-state">
              <div className="empty-orbit"><span>+</span><i /><b /></div>
              <p className="eyebrow">WAITING FOR INPUT</p>
              <h3>Your analysis canvas is ready.</h3>
              <p>Submit one or more modalities to reveal class probabilities, reliability scores, and adaptive fusion weights.</p>
            </div>
          )}
        </div>
        </div>
    </main>
  )
}

function OverviewPage({ history, modelInfo }: { history: AnalysisResult[]; modelInfo: ModelInfo | null }) {
  const averageConfidence = history.length
    ? Math.round(history.reduce((sum, item) => sum + item.confidence, 0) / history.length * 100)
    : 0
  const modalityCount = new Set(history.flatMap((item) => item.available_modalities)).size

  return (
    <main className="page-shell">
      <div className="page-heading"><p className="eyebrow accent-label">PROJECT OVERVIEW / 02</p><h2>A research system<br /><em>built for evidence.</em></h2><p>Track the current state of the Nexus AI multimodal inference project and its evaluation workspace.</p></div>
      <div className="overview-stats">
        <div><span>ANALYSIS RUNS</span><strong>{history.length}</strong><small>Recorded in workspace</small></div>
        <div><span>AVG. CONFIDENCE</span><strong>{averageConfidence}%</strong><small>Across available runs</small></div>
        <div><span>MODALITIES USED</span><strong>{modalityCount || 0}/5</strong><small>Image, text, audio, video, doc</small></div>
      </div>
      <section className="overview-grid">
        <div className="content-block"><p className="eyebrow">THE PROBLEM</p><h3>One signal rarely tells the whole story.</h3><p>Real-world inputs arrive as a mixture of language, visual context, sound, and motion. Nexus aligns those sources in a shared embedding space so predictions can use complementary evidence instead of treating each input in isolation.</p></div>
        <div className="content-block"><p className="eyebrow">CURRENT MODEL</p><h3>{modelInfo?.architecture ?? 'Nexus Multimodal Transformer'}</h3><p>{modelInfo ? `${modelInfo.num_parameters.toLocaleString()} trainable and pretrained parameters with a ${modelInfo.common_embedding_dim}-dimensional common representation.` : 'Model metadata will appear when the inference service is online.'}</p></div>
      </section>
      <section className="objective-strip"><p className="eyebrow">PROJECT OBJECTIVES</p><div><span>01</span><strong>Align heterogeneous signals</strong><small>Map every input into a shared representation.</small></div><div><span>02</span><strong>Measure input reliability</strong><small>Reduce the impact of noisy or missing modalities.</small></div><div><span>03</span><strong>Explain the prediction</strong><small>Expose probabilities, weights, and processing details.</small></div></section>
      <Link to="/methodology" className="text-link">Read the methodology <span>-&gt;</span></Link>
    </main>
  )
}

function MethodologyPage({ modelInfo }: { modelInfo: ModelInfo | null }) {
  const stages = ['Input preprocessing', 'Modality encoding', 'Cross-modal attention', 'Adaptive fusion', 'Prediction and report']
  return (
    <main className="page-shell methodology-page">
      <div className="page-heading"><p className="eyebrow accent-label">METHOD / 03</p><h2>From raw inputs<br /><em>to reliable output.</em></h2><p>A transparent view of the pipeline powering the final-year project.</p></div>
      <div className="method-layout">
        <section className="pipeline-list"><p className="eyebrow">INFERENCE PIPELINE</p>{stages.map((stage, index) => <div className="pipeline-step" key={stage}><span>0{index + 1}</span><strong>{stage}</strong><b>-&gt;</b></div>)}</section>
        <section className="method-copy"><p className="eyebrow">RESEARCH CONTRIBUTION</p><h3>Reliability-aware multimodal learning</h3><p>Nexus estimates the quality of each available modality before fusion. Strong signals receive more influence, while noisy or missing inputs are prevented from dominating the final representation.</p><div className="method-callout"><span>ACTIVE EMBEDDING SPACE</span><strong>{modelInfo?.common_embedding_dim ?? '—'} dimensions</strong><small>Shared representation across all encoders</small></div>{modelInfo?.proposed_components?.length ? <div className="component-list"><p className="eyebrow">PROPOSED COMPONENTS</p>{modelInfo.proposed_components.map((component) => <span key={component}>{component}</span>)}</div> : null}</section>
      </div>
    </main>
  )
}

function LandingPage() {
  const supportedInputs = [
    { name: 'Image', detail: 'Visual input with image preprocessing and optional OCR evidence' },
    { name: 'Text', detail: 'Claims, captions, or longer text for text preprocessing' },
    { name: 'Audio', detail: 'Audio clips with transcription and acoustic feature extraction' },
    { name: 'Video', detail: 'Video clips sampled into frames for temporal analysis' },
  ]

  const fusionModes = [
    { name: 'Shared projection', detail: 'Maps available modality embeddings into a common representation space' },
    { name: 'Reliability estimation', detail: 'Scores the quality of each supplied modality before fusion' },
    { name: 'Adaptive fusion', detail: 'Combines the modalities that were actually provided in the request' },
    { name: 'Cross-modal attention', detail: 'Models interactions between available modality representations' },
    { name: 'Multimodal transformer', detail: 'Processes the fused representation before classification' },
    { name: 'Prediction head', detail: 'Returns class scores and supporting analysis metadata' },
  ]

  const capabilityCards = [
    { title: 'Signal coverage', text: 'Text, image, audio, video, OCR, transcripts, and evidence bundles all feed the same inference engine.' },
    { title: 'Reliability estimation', text: 'The pipeline estimates relative input quality before fusion; this does not guarantee improved accuracy.' },
    { title: 'Explainable output', text: 'The system exposes probabilities, quality audit tables, weights, and recommendations.' },
    { title: 'Decision support', text: 'Outputs are designed for research and operational review, not blind automation.' },
    { title: 'Research-ready workflow', text: 'Inspect saved analyses, stage labeled datasets, and record experiment notes in one workspace.' },
    { title: 'Explicit uncertainty', text: 'Predictions and confidence are model outputs and need independent labeled evaluation before research claims.' },
  ]

  const researchMetrics = [
    { label: 'Supported modalities', value: '5', detail: 'Image, text, audio, video, and document' },
    { label: 'Fusion approach', value: 'Adaptive', detail: 'Reliability-aware fusion over available modalities' },
    { label: 'Research workflow', value: 'End to end', detail: 'Analyze, inspect, train, and record experiments' },
    { label: 'Model status', value: 'Prototype', detail: 'Train on labeled data and validate independently' },
  ]

  return (
    <main className="page-shell feature-page">
      <div className="feature-hero">
        <div>
          <p className="eyebrow accent-label">NEXUS AI</p>
          <h2>One workspace for<br /><em>every signal.</em></h2>
          <p>Reliability-aware multimodal analysis for text, audio, image, and video, with fusion systems designed to combine context, quality, and uncertainty into a single decision.</p>
          <Link className="analyze-button landing-action" to="/">Open workspace <span>-&gt;</span></Link>
        </div>

        <div className="signal-visual" aria-label="Multimodal data overview">
          <div className="signal-panel image-panel">
            <span>Image</span>
            <strong>Vision</strong>
          </div>
          <div className="signal-panel text-panel">
            <span>Text</span>
            <strong>Language</strong>
          </div>
          <div className="signal-panel audio-panel">
            <span>Audio</span>
            <strong>Sound</strong>
          </div>
          <div className="signal-panel video-panel">
            <span>Video</span>
            <strong>Motion</strong>
          </div>
          <div className="signal-node signal-core">Fusion</div>
        </div>
      </div>

      <section className="research-metrics">
        {researchMetrics.map((item) => (
          <article key={item.label} className="metric-tile">
            <span>{item.label}</span>
            <strong>{item.value}</strong>
            <small>{item.detail}</small>
          </article>
        ))}
      </section>

      <div className="showcase-grid">
        <section className="showcase-card">
          <p className="eyebrow">SUPPORTED INPUTS</p>
          <div className="showcase-list">
            {supportedInputs.map((item) => (
              <div key={item.name} className="showcase-item">
                <span className="signal-chip">{item.name}</span>
                <small>{item.detail}</small>
              </div>
            ))}
          </div>
        </section>

        <section className="showcase-card">
          <p className="eyebrow">FUSION STRATEGIES</p>
          <div className="showcase-list">
            {fusionModes.map((item) => (
              <div key={item.name} className="showcase-item">
                <span className="signal-chip alt">{item.name}</span>
                <small>{item.detail}</small>
              </div>
            ))}
          </div>
        </section>
      </div>

      <section className="feature-capability-grid">
        {capabilityCards.map((item) => (
          <article key={item.title} className="showcase-card capability-card">
            <p className="eyebrow">CAPABILITY</p>
            <h3>{item.title}</h3>
            <p>{item.text}</p>
          </article>
        ))}
      </section>
      <Link to="/login" className="text-link">Authentication status <span>-&gt;</span></Link>
    </main>
  )
}

function LoginPage() {
  return (
    <main className="page-shell feature-page">
      <p className="eyebrow accent-label">AUTHENTICATION</p>
      <h2>Research access<br /><em>is local-only.</em></h2>
      <p>This prototype does not have a backend identity provider. No credentials are needed to use the local research workspace.</p>
      <Link className="analyze-button landing-action" to="/">Continue to workspace <span>-&gt;</span></Link>
    </main>
  )
}

function SettingsPage({
  apiHealth, modelInfo, llmStatus, onConfigureLLM,
}: {
  apiHealth: { status: string; device: string } | null
  modelInfo: ModelInfo | null
  llmStatus: Awaited<ReturnType<typeof fetchLLMStatus>> | null
  onConfigureLLM: () => void
}) {
  return (
    <main className="page-shell feature-page">
      <div className="page-heading">
        <p className="eyebrow accent-label">SETTINGS / RUNTIME</p>
        <h2>System<br /><em>configuration.</em></h2>
        <p>Live service information and available integrations. Secrets and server environment variables are never displayed here.</p>
      </div>
      <section className="settings-list" aria-label="Runtime status">
        <span>API status</span><strong>{apiHealth?.status ?? 'Connecting'}</strong>
        <span>Inference device</span><strong>{apiHealth?.device ?? 'Not available'}</strong>
        <span>Model architecture</span><strong>{modelInfo?.architecture ?? 'Not available'}</strong>
        <span>Embedding dimension</span><strong>{modelInfo ? `${modelInfo.common_embedding_dim}D` : 'Not available'}</strong>
        <span>Model parameters</span><strong>{modelInfo ? modelInfo.num_parameters.toLocaleString() : 'Not available'}</strong>
        <span>LLM integration</span><strong>{llmStatus ? (llmStatus.configured ? `Configured · ${llmStatus.provider_name}` : 'Not configured') : 'Status unavailable'}</strong>
        <span>Database</span><strong>Backend-managed · not exposed to browser</strong>
        <span>Authentication</span><strong>Not configured for this prototype</strong>
        <span>Reports</span><strong>PDF and structured exports available</strong>
      </section>
      <button className="analyze-button settings-action" type="button" onClick={onConfigureLLM}>Configure optional LLM <span>-&gt;</span></button>
    </main>
  )
}
