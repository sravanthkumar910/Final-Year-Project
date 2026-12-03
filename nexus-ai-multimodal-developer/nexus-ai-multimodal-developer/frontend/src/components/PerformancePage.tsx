import { useEffect, useState } from 'react'
import { isAxiosError } from 'axios'
import { fetchPerformance } from '../api/client'
import type { PerformanceSummary } from '../types/api'

export default function PerformancePage() {
  const [summary, setSummary] = useState<PerformanceSummary | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetchPerformance()
      .then(setSummary)
      .catch((err: unknown) => setError(isAxiosError<{ detail?: string }>(err)
        ? err.response?.data?.detail ?? err.message
        : err instanceof Error ? err.message : 'Could not load performance data.'))
  }, [])

  const modalityCounts = Object.entries(summary?.modalities ?? {})
  const maximumCount = Math.max(1, ...modalityCounts.map(([, count]) => count))

  return (
    <main className="page-shell performance-page">
      <div className="page-heading">
        <p className="eyebrow accent-label">EVALUATION / LIVE INFERENCE</p>
        <h2>System<br /><em>performance.</em></h2>
        <p>Operational summaries derived from saved inference runs. These are not ground-truth accuracy metrics.</p>
      </div>

      {error && <p className="error-banner" role="alert">{error}</p>}
      {!summary && !error ? <p className="dataset-empty">Loading performance summary…</p> : null}
      {summary && (
        <>
          <section className="performance-stats">
            <article><span>ANALYSIS RUNS</span><strong>{summary.runs}</strong><small>Saved inference requests</small></article>
            <article><span>MEAN MODEL CONFIDENCE</span><strong>{summary.runs ? `${(summary.average_confidence * 100).toFixed(1)}%` : '—'}</strong><small>Uncalibrated score, not accuracy</small></article>
            <article><span>MEAN INFERENCE LATENCY</span><strong>{summary.runs ? `${Math.round(summary.average_latency_ms)} ms` : '—'}</strong><small>Across saved runs</small></article>
          </section>

          <section className="modality-performance-card">
            <div className="dataset-section-heading">
              <div><p className="eyebrow">INPUT COVERAGE</p><h3>Modality usage</h3></div>
              <span className="performance-total">{summary.runs} total runs</span>
            </div>
            <div className="modality-bars">
              {modalityCounts.map(([modality, count]) => (
                <div className="modality-bar-row" key={modality}>
                  <div className="modality-bar-label"><span>{modality}</span><strong>{count} runs</strong></div>
                  <div className="modality-bar-track"><span style={{ width: `${count / maximumCount * 100}%` }} /></div>
                </div>
              ))}
            </div>
            {summary.runs === 0 && <p className="dataset-empty">Run an analysis to see modality coverage here.</p>}
          </section>

          <div className="training-notice">
            <strong>Evaluation note:</strong> Confidence, input quality and latency describe model/runtime behavior only. Precision, recall, F1 and accuracy require a labeled test set and are not reported as measured results.
          </div>
        </>
      )}
    </main>
  )
}
