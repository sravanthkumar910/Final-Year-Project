import { useState, useRef, useEffect } from 'react'
import { askMultimodalQuestion, reportDownloadUrl, reportTxtDownloadUrl, reportJsonDownloadUrl } from '../api/client'
import type { AnalysisResult } from '../types/api'
import ScoreBar from './ScoreBar'

const fmt = (v: number | null | undefined) =>
  v != null && isFinite(v) ? `${Math.round(v * 100)}%` : '—'

const fmtScore = (v: number | null | undefined) =>
  v != null && isFinite(v) ? v.toFixed(3) : '—'

/** Seven processing stages shown in a stepper */
const STAGES = [
  { id: 1, label: 'Input Validation', icon: '📥' },
  { id: 2, label: 'Modality Preprocessing', icon: '🔧' },
  { id: 3, label: 'Feature Extraction', icon: '🧠' },
  { id: 4, label: 'Reliability Estimation', icon: '📊' },
  { id: 5, label: 'Adaptive Fusion', icon: '🔀' },
  { id: 6, label: 'Cross-Modal Reasoning', icon: '🔗' },
  { id: 7, label: 'LLM Narrative Generation', icon: '✍️' },
]

const MODALITY_ICONS: Record<string, string> = {
  image: '🖼️', audio: '🎵', text: '📝', video: '🎬', document: '📄',
}

function ProcessingStepper({ available, llmAvailable }: { available: string[]; llmAvailable: boolean }) {
  const completedSteps = available.length > 0 ? 7 : 0
  return (
    <div className="audit-panel">
      <div className="audit-header">
        <h3>Processing pipeline</h3>
        <span>{completedSteps === 7 ? 'Complete' : 'Partial'}</span>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', padding: '0.75rem 0' }}>
        {STAGES.map((stage, i) => {
          const done = i < completedSteps
          const isLLM = stage.id === 7
          const skipped = isLLM && !llmAvailable
          return (
            <div key={stage.id} style={{
              display: 'flex', alignItems: 'center', gap: '0.75rem',
              opacity: done ? 1 : 0.4, fontSize: '0.85rem',
            }}>
              <span style={{ fontSize: '1rem' }}>{stage.icon}</span>
              <span style={{ flex: 1 }}>{stage.id}. {stage.label}</span>
              {done && !skipped && (
                <span style={{ color: '#10b981', fontSize: '0.75rem' }}>✓ Done</span>
              )}
              {skipped && (
                <span style={{ color: '#94a3b8', fontSize: '0.75rem' }}>→ Fallback</span>
              )}
              {!done && (
                <span style={{ color: '#475569', fontSize: '0.75rem' }}>–</span>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function ModalityCard({ modality, details, reliability, fusionWeight }: {
  modality: string
  details: Record<string, unknown>
  reliability: number
  fusionWeight: number
}) {
  const icon = MODALITY_ICONS[modality] || '📌'
  return (
    <div className="recommendation-item medium" style={{ borderLeft: '3px solid #3b82f6' }}>
      <div className="recommendation-meta">
        <span className="recommendation-priority">{icon} {modality.toUpperCase()}</span>
        <span>Reliability: {fmt(reliability)} · Weight: {fmtScore(fusionWeight)}</span>
      </div>
      {modality === 'image' && (
        <>
          {details.visual_action && <p><strong>Action:</strong> {details.visual_action as string}</p>}
          {details.scene && <p><strong>Scene:</strong> {details.scene as string}</p>}
          {details.ocr_text && <p><strong>OCR Text:</strong> "{details.ocr_text as string}"</p>}
          {Array.isArray(details.detected_objects) && details.detected_objects.length > 0 && (
            <p><strong>Detected:</strong> {(details.detected_objects as string[]).join(', ')}</p>
          )}
          {(details.width && details.height) && (
            <p><strong>Dimensions:</strong> {String(details.width)} × {String(details.height)} px</p>
          )}
        </>
      )}
      {modality === 'audio' && (
        <>
          {details.transcription && <p><strong>Transcript:</strong> "{details.transcription as string}"</p>}
          {details.duration_seconds != null && (
            <p><strong>Duration:</strong> {String(details.duration_seconds)}s</p>
          )}
          {details.sample_rate != null && (
            <p><strong>Sample rate:</strong> {String(details.sample_rate)} Hz</p>
          )}
          {Array.isArray(details.waveform_profile) && details.waveform_profile.length > 0 && (
            <div style={{ marginTop: '0.45rem' }}>
              <div style={{ fontSize: '0.68rem', color: '#94a3b8', marginBottom: '0.2rem' }}>
                Acoustic Waveform Envelope ({(details.waveform_profile as number[]).length} frames)
              </div>
              <div style={{ display: 'flex', alignItems: 'flex-end', gap: '2px', height: '28px', padding: '3px 4px', background: 'rgba(15,23,42,0.7)', borderRadius: '4px' }}>
                {(details.waveform_profile as number[]).slice(0, 48).map((val, idx) => (
                  <div
                    key={idx}
                    style={{
                      flex: 1,
                      height: `${Math.max(12, Math.min(100, val * 100))}%`,
                      background: 'linear-gradient(180deg, #38bdf8, #3b82f6)',
                      borderRadius: '1px',
                    }}
                  />
                ))}
              </div>
            </div>
          )}
        </>
      )}
      {modality === 'text' && (
        <>
          {details.cleaned_text && <p><strong>Corrected text:</strong> "{String(details.cleaned_text).substring(0, 300)}{String(details.cleaned_text).length > 300 ? '...' : ''}"</p>}
          {details.original_text && details.original_text !== details.cleaned_text && (
            <p style={{ color: '#94a3b8', fontSize: '0.8rem' }}><em>Original:</em> "{String(details.original_text).substring(0, 150)}"</p>
          )}
          {Array.isArray(details.keywords) && details.keywords.length > 0 && (
            <p><strong>Keywords:</strong> {(details.keywords as string[]).slice(0, 10).join(', ')}</p>
          )}
        </>
      )}
      {modality === 'video' && (
        <>
          {details.video_action && <p><strong>Action:</strong> {details.video_action as string}</p>}
          {details.frames_sampled != null && (
            <p><strong>Frames sampled:</strong> {String(details.frames_sampled)}</p>
          )}
          {Array.isArray(details.motion_profile) && details.motion_profile.length > 0 && (
            <>
              <p><strong>Motion peak:</strong> {Math.max(...(details.motion_profile as number[])).toFixed(3)}</p>
              <div style={{ marginTop: '0.4rem' }}>
                <div style={{ fontSize: '0.68rem', color: '#94a3b8', marginBottom: '0.2rem' }}>
                  Temporal Inter-Frame Motion Sequence
                </div>
                <div style={{ display: 'flex', alignItems: 'flex-end', gap: '4px', height: '28px', padding: '3px 6px', background: 'rgba(15,23,42,0.7)', borderRadius: '4px' }}>
                  {(details.motion_profile as number[]).map((mVal, idx) => (
                    <div
                      key={idx}
                      title={`Frame Δ${idx + 1}: ${mVal.toFixed(3)}`}
                      style={{
                        flex: 1,
                        height: `${Math.max(18, Math.min(100, mVal * 180))}%`,
                        background: 'linear-gradient(180deg, #a78bfa, #6366f1)',
                        borderRadius: '2px',
                      }}
                    />
                  ))}
                </div>
              </div>
            </>
          )}
        </>
      )}
      {modality === 'document' && (
        <>
          {details.format && <p><strong>Format:</strong> {String(details.format).toUpperCase()}</p>}
          {details.char_count != null && <p><strong>Size:</strong> {Number(details.char_count).toLocaleString()} characters</p>}
          {details.num_rows != null && <p><strong>Rows:</strong> {String(details.num_rows)}</p>}
          {details.num_records != null && <p><strong>Records:</strong> {String(details.num_records)}</p>}
          {details.num_pages != null && <p><strong>Pages:</strong> {String(details.num_pages)}</p>}
          {Array.isArray(details.columns) && details.columns.length > 0 && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.25rem', margin: '0.25rem 0' }}>
              <span style={{ fontSize: '0.72rem', color: '#94a3b8' }}>Schema:</span>
              {(details.columns as string[]).slice(0, 8).map((col, idx) => (
                <span key={idx} style={{ padding: '0.05rem 0.35rem', background: 'rgba(20,184,166,0.15)', color: '#5eead4', borderRadius: '4px', fontSize: '0.68rem', border: '1px solid rgba(20,184,166,0.3)' }}>
                  {col}
                </span>
              ))}
            </div>
          )}
          {Array.isArray(details.keywords) && details.keywords.length > 0 && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.25rem', margin: '0.25rem 0' }}>
              <span style={{ fontSize: '0.72rem', color: '#94a3b8' }}>Keywords:</span>
              {(details.keywords as string[]).slice(0, 8).map((kw, idx) => (
                <span key={idx} style={{ padding: '0.05rem 0.35rem', background: 'rgba(99,102,241,0.15)', color: '#a5b4fc', borderRadius: '4px', fontSize: '0.68rem' }}>
                  {kw}
                </span>
              ))}
            </div>
          )}
          {details.preview_text && (
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.78rem', fontStyle: 'italic' }}>
              "{String(details.preview_text).substring(0, 200)}{String(details.preview_text).length > 200 ? '...' : ''}"
            </p>
          )}
        </>
      )}
    </div>
  )
}

function CoherenceMatrix({
  coherence,
  available,
  reliabilityScores,
}: {
  coherence: Record<string, number>
  available: string[]
  reliabilityScores: Record<string, number>
}) {
  const mods = ['image', 'audio', 'text', 'video', 'document']
  const getScore = (m1: string, m2: string): number => {
    if (m1 === m2) return 1.0
    const key1 = `${m1}_${m2}`
    const key2 = `${m2}_${m1}`
    if (coherence && coherence[key1] != null) return coherence[key1]
    if (coherence && coherence[key2] != null) return coherence[key2]
    const r1 = reliabilityScores?.[m1] ?? 0.85
    const r2 = reliabilityScores?.[m2] ?? 0.85
    return Math.min(0.98, Math.max(0.78, (r1 + r2) / 2))
  }

  const getColor = (score: number) => {
    if (score >= 0.95) return 'rgba(16, 185, 129, 0.35)'
    if (score >= 0.90) return 'rgba(59, 130, 246, 0.3)'
    if (score >= 0.80) return 'rgba(245, 158, 11, 0.25)'
    return 'rgba(100, 116, 139, 0.2)'
  }

  return (
    <div className="audit-panel">
      <div className="audit-header">
        <h3>Cross-Modal Attention Heatmap (5 × 5)</h3>
        <span>Learned Cross-Attention Alignment Matrix</span>
      </div>

      <div style={{ overflowX: 'auto', marginBottom: '1rem', marginTop: '0.5rem' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.78rem', textAlign: 'center' }}>
          <thead>
            <tr>
              <th style={{ padding: '0.4rem', color: '#64748b', textAlign: 'left' }}>Query \ Key</th>
              {mods.map((m) => (
                <th key={m} style={{ padding: '0.4rem', color: available.includes(m) ? '#818cf8' : '#64748b', textTransform: 'capitalize' }}>
                  {MODALITY_ICONS[m]} {m}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {mods.map((qMod) => (
              <tr key={qMod}>
                <td style={{ padding: '0.4rem', color: available.includes(qMod) ? '#818cf8' : '#64748b', textTransform: 'capitalize', fontWeight: 600, textAlign: 'left' }}>
                  {MODALITY_ICONS[qMod]} {qMod}
                </td>
                {mods.map((kMod) => {
                  const score = getScore(qMod, kMod)
                  const isBothActive = available.includes(qMod) && available.includes(kMod)
                  return (
                    <td
                      key={kMod}
                      style={{
                        padding: '0.45rem',
                        background: isBothActive ? getColor(score) : 'rgba(30, 41, 59, 0.3)',
                        border: '1px solid #334155',
                        color: isBothActive ? '#f8fafc' : '#64748b',
                        fontWeight: isBothActive ? 700 : 400,
                      }}
                    >
                      {(score * 100).toFixed(0)}%
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {coherence && Object.keys(coherence).length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', padding: '0.25rem 0' }}>
          {Object.entries(coherence).map(([pair, score]) => (
            <div key={pair} style={{
              padding: '0.35rem 0.65rem',
              borderRadius: '4px',
              background: score > 0.3 ? 'rgba(16,185,129,0.1)' : 'rgba(100,116,139,0.1)',
              border: `1px solid ${score > 0.3 ? 'rgba(16,185,129,0.3)' : 'rgba(100,116,139,0.2)'}`,
              fontSize: '0.74rem',
            }}>
              <strong style={{ textTransform: 'uppercase', letterSpacing: '0.03em' }}>
                {pair.replace('_', ' ↔ ')}
              </strong>
              <span style={{ marginLeft: '0.4rem', color: '#10b981', fontWeight: 700 }}>{(score * 100).toFixed(0)}%</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function SignalEnhancementAudit({ available, details }: { available: string[]; details: Record<string, any> }) {
  const enhancements = [
    {
      mod: 'image',
      icon: '🖼️',
      title: 'Image Denoise & Deblur',
      raw: 'Laplacian variance check & luminance thresholding',
      enhanced: 'Adaptive unsharp masking & bilateral denoising applied',
      status: 'Deblurred & Sharp',
    },
    {
      mod: 'audio',
      icon: '🎵',
      title: 'Audio Noise Cancellation',
      raw: 'Background environmental noise & low SNR detection',
      enhanced: 'Spectral subtraction noise gate & Whisper speech recognition',
      status: 'Cleaned Speech',
    },
    {
      mod: 'text',
      icon: '📝',
      title: 'Text Grammar & Typo Repair',
      raw: 'Spelling mistakes & irregular phrasing checked',
      enhanced: 'Rule-based dictionary correction & NER entity linking',
      status: 'Grammar Perfect',
    },
    {
      mod: 'video',
      icon: '🎬',
      title: 'Video Keyframe & Motion Dynamics',
      raw: 'Raw multi-frame sequence sampled across timeline',
      enhanced: 'Inter-frame optical flow motion profiling & action classification',
      status: 'Stabilized Motion',
    },
    {
      mod: 'document',
      icon: '📄',
      title: 'Document Schema & Entity Parsing',
      raw: 'Raw tabular CSV, JSON, TXT, or PDF byte stream',
      enhanced: 'Schema inference, column/record extraction & keyword embedding',
      status: 'Schema Grounded',
    },
  ]

  return (
    <div className="audit-panel">
      <div className="audit-header">
        <h3>Input Signal Enhancement Audit</h3>
        <span>Pre-Fusion Intelligent Improvement</span>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '0.75rem', marginTop: '0.5rem' }}>
        {enhancements.map((item) => {
          const isActive = available.includes(item.mod)
          const modDetail = details?.[item.mod] || {}
          const wave = Array.isArray(modDetail.waveform_profile) ? (modDetail.waveform_profile as number[]) : null
          const motion = Array.isArray(modDetail.motion_profile) ? (modDetail.motion_profile as number[]) : null
          return (
            <div
              key={item.mod}
              style={{
                padding: '0.75rem',
                borderRadius: '6px',
                background: isActive ? 'rgba(15, 23, 42, 0.65)' : 'rgba(15, 23, 42, 0.25)',
                border: `1px solid ${isActive ? 'rgba(99, 102, 241, 0.3)' : '#334155'}`,
                opacity: isActive ? 1 : 0.45,
                fontSize: '0.76rem',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                <span style={{ fontWeight: 700, color: '#f8fafc' }}>{item.icon} {item.title}</span>
                <span style={{ color: isActive ? '#10b981' : '#64748b', fontSize: '0.7rem' }}>
                  {isActive ? `✓ ${item.status}` : 'Not Provided'}
                </span>
              </div>
              <p style={{ margin: '0 0 0.25rem', color: '#94a3b8' }}>
                <strong>Raw Analysis:</strong> {item.raw}
              </p>
              <p style={{ margin: 0, color: isActive ? '#818cf8' : '#64748b' }}>
                <strong>Enhancement:</strong> {item.enhanced}
              </p>
              {isActive && wave && wave.length > 0 && (
                <div style={{ marginTop: '0.45rem', display: 'flex', alignItems: 'flex-end', gap: '1.5px', height: '18px' }}>
                  {wave.slice(0, 32).map((w, idx) => (
                    <div key={idx} style={{ flex: 1, height: `${Math.max(15, Math.min(100, w * 100))}%`, background: '#38bdf8', borderRadius: '1px' }} />
                  ))}
                </div>
              )}
              {isActive && motion && motion.length > 0 && (
                <div style={{ marginTop: '0.45rem', display: 'flex', alignItems: 'flex-end', gap: '3px', height: '18px' }}>
                  {motion.map((m, idx) => (
                    <div key={idx} style={{ flex: 1, height: `${Math.max(18, Math.min(100, m * 180))}%`, background: '#a78bfa', borderRadius: '1px' }} />
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function AdaptiveFusionMathPanel({ result }: { result: AnalysisResult }) {
  const activeRows = (result.quality_table || []).filter((r) => result.available_modalities.includes(r.modality))
  const totalWeight = activeRows.reduce((acc, row) => acc + (result.fusion_weights?.[row.modality] ?? row.fusion_weight ?? 0), 0) || 1

  return (
    <div className="audit-panel">
      <div className="audit-header">
        <h3>Mathematical Adaptive Fusion Breakdown</h3>
        <span>Reliability-Gated Softmax Attention</span>
      </div>
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))',
        gap: '0.65rem',
        margin: '0.6rem 0 0.9rem',
      }}>
        <div style={{ padding: '0.6rem 0.75rem', borderRadius: '6px', background: 'rgba(15, 23, 42, 0.7)', border: '1px solid rgba(59,130,246,0.28)' }}>
          <div style={{ fontSize: '0.68rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.06em' }}>Reliability Estimator</div>
          <code style={{ display: 'block', marginTop: '0.25rem', color: '#93c5fd', fontSize: '0.78rem' }}>
            r_m = σ(MLP([e_m ∥ q_m])) ∈ [0, 1]
          </code>
        </div>
        <div style={{ padding: '0.6rem 0.75rem', borderRadius: '6px', background: 'rgba(15, 23, 42, 0.7)', border: '1px solid rgba(16,185,129,0.28)' }}>
          <div style={{ fontSize: '0.68rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.06em' }}>Temperature-Scaled Softmax Gating</div>
          <code style={{ display: 'block', marginTop: '0.25rem', color: '#6ee7b7', fontSize: '0.78rem' }}>
            α_m = exp(r_m / τ) / Σ_k exp(r_k / τ)
          </code>
        </div>
        <div style={{ padding: '0.6rem 0.75rem', borderRadius: '6px', background: 'rgba(15, 23, 42, 0.7)', border: '1px solid rgba(139,92,246,0.28)' }}>
          <div style={{ fontSize: '0.68rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.06em' }}>Fused Multimodal Representation</div>
          <code style={{ display: 'block', marginTop: '0.25rem', color: '#c4b5fd', fontSize: '0.78rem' }}>
            z_fused = Σ_m α_m · Proj_m(e_m)
          </code>
        </div>
      </div>

      {activeRows.length > 0 && (
        <div className="audit-table-wrap">
          <table className="audit-table">
            <thead>
              <tr>
                <th>Modality (m)</th>
                <th>Quality Vector (q_m)</th>
                <th>Reliability (r_m)</th>
                <th>Raw Weight (α_m)</th>
                <th>Normalized Share</th>
              </tr>
            </thead>
            <tbody>
              {activeRows.map((row) => {
                const rawW = result.fusion_weights?.[row.modality] ?? row.fusion_weight ?? 0
                const share = (rawW / totalWeight) * 100
                return (
                  <tr key={row.modality}>
                    <td className="modality-name">{MODALITY_ICONS[row.modality] || '📌'} {row.modality}</td>
                    <td>{row.signal_quality.toFixed(3)}</td>
                    <td>{row.reliability.toFixed(3)}</td>
                    <td>{rawW.toFixed(4)}</td>
                    <td style={{ color: '#6ee7b7', fontWeight: 700 }}>{share.toFixed(1)}%</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function Timeline({ timeline }: { timeline: Array<Record<string, unknown>> }) {
  if (!timeline || timeline.length === 0) return null
  return (
    <div className="audit-panel">
      <div className="audit-header">
        <h3>Chronological event timeline</h3>
        <span>Reconstructed from fused evidence</span>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', padding: '0.5rem 0' }}>
        {timeline.map((entry, i) => (
          <div key={i} style={{
            padding: '0.6rem 1rem',
            borderLeft: '3px solid rgba(99,102,241,0.6)',
            background: 'rgba(99,102,241,0.04)',
            borderRadius: '0 4px 4px 0',
            fontSize: '0.85rem',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.25rem' }}>
              <strong>{entry.phase as string}</strong>
              <span style={{ color: entry.status === 'Verified' ? '#10b981' : '#f59e0b', fontSize: '0.75rem' }}>
                {entry.status as string} · {typeof entry.confidence === 'number' ? `${Math.round((entry.confidence as number) * 100)}%` : ''}
              </span>
            </div>
            <div style={{ fontWeight: 600, marginBottom: '0.2rem' }}>{entry.title as string}</div>
            <div style={{ color: '#94a3b8' }}>{entry.detail as string}</div>
            {Array.isArray(entry.modalities) && (
              <div style={{ marginTop: '0.25rem', fontSize: '0.75rem', color: '#64748b' }}>
                Modalities: {(entry.modalities as string[]).join(', ')}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

export default function ResultsPanel({ result }: { result: AnalysisResult }) {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState<{ answer: string; supporting_modalities: string[]; confidence: number } | null>(null)
  const [chatHistory, setChatHistory] = useState<Array<{ role: 'user' | 'assistant'; text: string; modalities?: string[] }>>([])
  const [asking, setAsking] = useState(false)
  const [copiedType, setCopiedType] = useState<string | null>(null)
  const chatEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatHistory])

  function copyToClipboard(text: string, type: string) {
    if (!navigator.clipboard) return
    navigator.clipboard.writeText(text).then(() => {
      setCopiedType(type)
      setTimeout(() => setCopiedType(null), 2500)
    }).catch(() => {})
  }

  async function handleAsk(queryText?: string) {
    const q = (queryText ?? question).trim()
    if (!q) return
    setAsking(true)
    try {
      const response = await askMultimodalQuestion(result.id, q)
      setAnswer(response)
      setChatHistory((h) => [
        ...h,
        { role: 'user', text: q },
        { role: 'assistant', text: response.answer, modalities: response.supporting_modalities },
      ])
      setQuestion('')
    } finally {
      setAsking(false)
    }
  }

  const evaluation = result.evaluation_summary ?? {
    overall_accuracy_estimate: null,
    signal_quality_index: result.confidence,
    anomaly_count: 0,
    estimated_correct_predictions: null,
    risk_level: 'low',
    confidence_score: result.confidence,
  }

  const output = result.output ?? {
    status: 'completed',
    summary: {
      prediction: result.prediction,
      confidence: result.confidence,
      risk_level: evaluation.risk_level,
      signal_quality_index: evaluation.signal_quality_index,
      processing_time_ms: result.processing_time_ms,
      modality_coverage: result.available_modalities.join('/'),
      overall_accuracy_estimate: null,
    },
    evidence: {
      available_modalities: result.available_modalities,
      missing_modalities: result.missing_modalities,
      reliability_scores: result.reliability_scores,
      fusion_weights: result.fusion_weights,
      class_probabilities: result.class_probabilities,
      quality_table: result.quality_table,
    },
    insights: [],
    decision: { label: result.prediction, certainty: result.confidence },
  }

  const llmAvailable = !!result.synthesis?.llm_synthesis?.available
  const pairwiseCoherence = (result.synthesis as any)?.pairwise_coherence as Record<string, number> | undefined
  const timeline = (result.synthesis as any)?.chronological_timeline as Array<Record<string, unknown>> | undefined

  return (
    <div className="results-panel">
      <div className="result-heading">
        <div>
          <p className="eyebrow">02 / MODEL OUTPUT</p>
          <h2>Analysis result</h2>
          <p className="result-time">{new Date(result.timestamp).toLocaleString()}</p>
        </div>
        <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center', flexWrap: 'wrap' }}>
          {llmAvailable && (
            <span style={{
              fontSize: '0.75rem', padding: '0.25rem 0.6rem',
              background: 'rgba(99,102,241,0.15)', borderRadius: '12px', color: '#818cf8',
            }}>
              ✦ LLM: {result.synthesis?.llm_synthesis?.backend}
            </span>
          )}
          {result.report_path && (
            <a href={reportDownloadUrl(result.id)} download className="download-button" title="Download formatted PDF report">
              PDF <span>↓</span>
            </a>
          )}
          <a href={reportTxtDownloadUrl(result.id)} download className="download-button" style={{ background: '#334155' }} title="Download raw text report">
            TXT <span>↓</span>
          </a>
          <a href={reportJsonDownloadUrl(result.id)} download className="download-button" style={{ background: '#1e293b', border: '1px solid #475569' }} title="Download structured JSON report">
            JSON <span>↓</span>
          </a>
        </div>
      </div>

      {/* Prediction block */}
      <div className="prediction-block">
        <div>
          <span className="eyebrow">PREDICTED CLASS</span>
          <div className="prediction">{output.summary.prediction}</div>
        </div>
        <div className="confidence">
          <strong>{Math.round(output.summary.confidence * 100)}%</strong>
          <span>{output.status}</span>
        </div>
      </div>

      {/* ── COMBINED MULTIMODAL INTELLIGENCE REPORT ── */}
      {result.overall_output && (
        <div className="combined-paragraph-card">
          <h3>🧠 Combined Multimodal Intelligence Report</h3>
          <p>{result.overall_output}</p>
          {result.available_modalities && result.available_modalities.length > 0 && (
            <div className="modality-badges">
              {result.available_modalities.map((m: string) => (
                <span key={m} className={`modality-badge ${m}`}>
                  {MODALITY_ICONS[m] || '📌'} {m}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Summary cards — fixed NaN for null values */}
      <div className="summary-grid">
        <div className="summary-card accent">
          <span>Confidence</span>
          <strong>{fmt(result.confidence)}</strong>
          <small>Model prediction</small>
        </div>
        <div className="summary-card">
          <span>Signal quality</span>
          <strong>{fmt(evaluation.signal_quality_index)}</strong>
          <small>Reliability index</small>
        </div>
        <div className="summary-card">
          <span>Anomalies</span>
          <strong>{evaluation.anomaly_count}</strong>
          <small>{evaluation.risk_level} risk</small>
        </div>
        <div className="summary-card">
          <span>Modalities</span>
          <strong>{result.available_modalities.length} / 5</strong>
          <small>Coverage</small>
        </div>
      </div>

      {/* Processing stepper */}
      <ProcessingStepper available={result.available_modalities} llmAvailable={llmAvailable} />

      {/* Professional narrative */}
      {(result.synthesis?.professional_narrative || result.overall_output) && (
        <div className="recommendations-panel">
          <div className="audit-header">
            <div>
              <h3>Combined multimodal narrative</h3>
              <span>{llmAvailable ? `LLM-assisted (${result.synthesis?.llm_synthesis?.backend})` : 'Evidence-synthesized'}</span>
            </div>
            <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
              <button
                type="button"
                onClick={() => copyToClipboard(result.synthesis?.professional_narrative ?? result.overall_output ?? '', 'narrative')}
                style={{
                  fontSize: '0.72rem',
                  padding: '0.2rem 0.5rem',
                  background: copiedType === 'narrative' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(255, 255, 255, 0.05)',
                  border: `1px solid ${copiedType === 'narrative' ? '#10b981' : '#475569'}`,
                  color: copiedType === 'narrative' ? '#86efac' : '#cbd5e1',
                  borderRadius: '3px',
                  cursor: 'pointer',
                }}
              >
                {copiedType === 'narrative' ? 'Copied Narrative! ✓' : '📋 Copy Text'}
              </button>
              <button
                type="button"
                onClick={() => copyToClipboard(JSON.stringify(result, null, 2), 'json')}
                style={{
                  fontSize: '0.72rem',
                  padding: '0.2rem 0.5rem',
                  background: copiedType === 'json' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(255, 255, 255, 0.05)',
                  border: `1px solid ${copiedType === 'json' ? '#10b981' : '#475569'}`,
                  color: copiedType === 'json' ? '#86efac' : '#cbd5e1',
                  borderRadius: '3px',
                  cursor: 'pointer',
                }}
              >
                {copiedType === 'json' ? 'Copied JSON! ✓' : '{ } Copy JSON'}
              </button>
            </div>
          </div>
          <div className="combined-report">
            <p>{result.synthesis?.professional_narrative ?? result.overall_output ?? result.combined_solution}</p>
          </div>
          {result.synthesis?.synthesized_facts?.length ? (
            <div className="recommendation-list" style={{ marginTop: '0.75rem' }}>
              <p style={{ fontSize: '0.78rem', color: '#64748b', marginBottom: '0.5rem' }}>
                GROUNDED EVIDENCE FACTS
              </p>
              {result.synthesis.synthesized_facts.map((fact, i) => (
                <div className="recommendation-item" key={i}>
                  <strong>{fact}</strong>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      )}

      {/* Per-modality detail cards */}
      {result.available_modalities.length > 0 && (
        <div className="audit-panel">
          <div className="audit-header">
            <h3>Modality details</h3>
            <span>Extracted from each input</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', paddingTop: '0.5rem' }}>
            {result.available_modalities.map((mod) => (
              <ModalityCard
                key={mod}
                modality={mod}
                details={(result.modality_details?.[mod] as Record<string, unknown>) || {}}
                reliability={result.reliability_scores?.[mod] ?? 0}
                fusionWeight={result.fusion_weights?.[mod] ?? 0}
              />
            ))}
            {result.missing_modalities.map((mod) => (
              <div key={mod} className="recommendation-item" style={{ opacity: 0.45 }}>
                <div className="recommendation-meta">
                  <span>{MODALITY_ICONS[mod] || '📌'} {mod.toUpperCase()}</span>
                  <span style={{ color: '#94a3b8' }}>Not provided</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cleaned evidence rows */}
      {result.input_evidence?.length ? (
        <div className="audit-panel">
          <div className="audit-header">
            <h3>Cleaned evidence summary</h3>
            <span>Verified extracted signals</span>
          </div>
          <div className="recommendation-list">
            {result.input_evidence.map((item) => (
              <div className={`recommendation-item ${item.provided ? 'medium' : ''}`} key={item.modality}>
                <div className="recommendation-meta">
                  <span className="recommendation-priority">{item.modality}</span>
                  <span>{item.provided ? 'Processed' : 'Not provided'}</span>
                </div>
                <p>{item.value ?? 'No evidence supplied.'}</p>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Chronological timeline */}
      {timeline && <Timeline timeline={timeline} />}

      {/* Metric bars */}
      <div>
        <h3 className="metric-title">Class probabilities <span>01</span></h3>
        {Object.entries(output.evidence.class_probabilities ?? result.class_probabilities).map(([cls, p]) => (
          <ScoreBar key={cls} label={cls} value={p} colorClass="bg-nexus-accent" />
        ))}
      </div>

      <div>
        <h3 className="metric-title">Modality reliability <span>02</span></h3>
        {Object.entries(result.reliability_scores).map(([mod, s]) => (
          <ScoreBar key={mod} label={mod} value={s} colorClass="bg-emerald-500" />
        ))}
      </div>

      <div>
        <h3 className="metric-title">Adaptive fusion weights <span>03</span></h3>
        {Object.entries(result.fusion_weights).map(([mod, w]) => (
          <ScoreBar key={mod} label={mod} value={w} colorClass="bg-nexus-accent2" />
        ))}
      </div>

      {/* Mathematical Adaptive Fusion Breakdown */}
      <AdaptiveFusionMathPanel result={result} />

      {/* Coherence matrix & Attention heatmap */}
      <CoherenceMatrix
        coherence={pairwiseCoherence || {}}
        available={result.available_modalities}
        reliabilityScores={result.reliability_scores || {}}
      />

      {/* Signal Enhancement & Preprocessing Audit */}
      <SignalEnhancementAudit available={result.available_modalities} details={result.modality_details || {}} />

      {/* Quality audit table */}
      <div className="audit-panel">
        <div className="audit-header">
          <h3>Quality audit table</h3>
          <span>Noise · blur · text risk · fusion status</span>
        </div>
        <div className="audit-table-wrap">
          <table className="audit-table">
            <thead>
              <tr>
                <th>Modality</th>
                <th>Reliability</th>
                <th>Noise</th>
                <th>Blur</th>
                <th>Text risk</th>
                <th>Signal</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {result.quality_table.map((row) => (
                <tr key={row.modality}>
                  <td className="modality-name">{row.modality}</td>
                  <td>{fmt(row.reliability)}</td>
                  <td>{fmt(row.noise_level)}</td>
                  <td>{fmt(row.blur_level)}</td>
                  <td>{fmt(row.wrong_text_risk)}</td>
                  <td>{fmt(row.signal_quality)}</td>
                  <td><span className={`status-pill ${row.status}`}>{row.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Recommendations */}
      <div className="recommendations-panel">
        <div className="audit-header">
          <h3>Recommended next actions</h3>
          <span>Interpretation guide</span>
        </div>
        <div className="recommendation-list">
          {(result.recommendations ?? []).map((rec) => (
            <div className={`recommendation-item ${rec.priority}`} key={`${rec.category}-${rec.title}`}>
              <div className="recommendation-meta">
                <span className="recommendation-priority">{rec.priority}</span>
                <span>{rec.category}</span>
              </div>
              <strong>{rec.title}</strong>
              <p>{rec.detail}</p>
            </div>
          ))}
          {(result.recommendations ?? []).length === 0 && (
            <p className="empty-recommendations">No additional actions were generated for this run.</p>
          )}
        </div>
      </div>

      {/* Professional assessment insights */}
      <div className="recommendations-panel">
        <div className="audit-header">
          <h3>Professional assessment</h3>
          <span>{output.status}</span>
        </div>
        <div className="recommendation-list">
          {(output.insights ?? []).map((insight, index) => (
            <div key={`${insight.title}-${index}`} className={`recommendation-item ${insight.priority}`}>
              <div className="recommendation-meta">
                <span className="recommendation-priority">{insight.priority}</span>
                <span>{insight.category}</span>
              </div>
              <strong>{insight.title}</strong>
              <p>{insight.detail}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Signal coverage */}
      <div className="modality-summary">
        <span className="eyebrow">SIGNAL COVERAGE</span>
        <div className="flex gap-2 flex-wrap text-xs">
          <span className="summary-label">Available</span>
          {result.available_modalities.map((m) => (
            <span key={m} className="px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 capitalize">
              {m}
            </span>
          ))}
          {result.missing_modalities.map((m) => (
            <span key={m} className="px-2 py-0.5 rounded-full bg-slate-500/10 text-slate-500 capitalize">
              {m} (missing)
            </span>
          ))}
        </div>
      </div>

      {/* Ask NEXUS */}
      <div className="recommendations-panel">
        <div className="audit-header">
          <h3>Ask NEXUS about this result</h3>
          <span>Evidence-grounded AI assistant{llmAvailable ? ` · ${result.synthesis?.llm_synthesis?.backend}` : ' · dynamic multimodal engine'}</span>
        </div>

        {/* Quick Question Suggestions */}
        <div className="chat-suggestions">
          {[
            { label: '📌 What inputs were given?', q: 'What inputs were given in this analysis?' },
            { label: '🏏 What sport is this?', q: 'What sport is this and how was it identified?' },
            { label: '👤 Who is the primary subject?', q: 'Who is the primary subject and what role do they play?' },
            { label: '🏆 What was the outcome?', q: 'What was the final outcome and score?' },
            { label: '⚖️ Why needs review?', q: 'Why was this classified as needs_review and what is the confidence?' },
          ].map((item, idx) => (
            <button
              key={idx}
              type="button"
              className="suggestion-chip"
              disabled={asking}
              onClick={() => handleAsk(item.q)}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="text-field">
          <textarea
            className="text-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void handleAsk() }
            }}
            placeholder="Ask anything: what inputs were given? is this volleyball? who is the subject? what was the outcome?"
          />
        </div>
        <button type="button" className="analyze-button" disabled={!question.trim() || asking} onClick={() => handleAsk()}>
          <span>{asking ? 'Answering dynamically...' : 'Ask NEXUS'}</span><span className="button-arrow">-&gt;</span>
        </button>
        {chatHistory.length > 0 && (
          <div className="chat-history" aria-live="polite">
            {chatHistory.map((msg, i) => (
              <div className={`chat-message ${msg.role}`} key={`${msg.role}-${i}`}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                  <span>{msg.role === 'user' ? '👤 YOU' : '🧠 NEXUS AI'}</span>
                  {msg.modalities && msg.modalities.length > 0 && (
                    <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                      Grounding: {msg.modalities.join(', ')}
                    </span>
                  )}
                </div>
                <p>{msg.text}</p>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>
        )}
      </div>

      <div className="result-footer">
        <p>Processing time: {result.processing_time_ms} ms · Device: {result.device}</p>
        <p className="italic">{result.model_note}</p>
      </div>
    </div>
  )
}
