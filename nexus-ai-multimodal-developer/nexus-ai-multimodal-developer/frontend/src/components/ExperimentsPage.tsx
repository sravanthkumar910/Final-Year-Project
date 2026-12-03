import { isAxiosError } from 'axios'
import { useEffect, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { createExperiment, deleteExperiment, fetchExperiments } from '../api/client'
import type { CreateExperimentPayload, ResearchExperiment } from '../types/api'

const emptyDraft: CreateExperimentPayload = {
  name: '',
  research_question: '',
  hypothesis: '',
  setup: '',
  status: 'planned',
  observations: '',
}

function messageFromError(error: unknown): string {
  if (isAxiosError<{ detail?: string }>(error)) {
    return error.response?.data?.detail ?? error.message
  }
  return error instanceof Error ? error.message : 'Could not complete the experiment request.'
}

function formatTimestamp(value: string): string {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? 'Date unavailable' : date.toLocaleString()
}

export default function ExperimentsPage() {
  const [experiments, setExperiments] = useState<ResearchExperiment[]>([])
  const [draft, setDraft] = useState<CreateExperimentPayload>(emptyDraft)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  async function refresh() {
    setLoading(true)
    setError(null)
    try {
      setExperiments(await fetchExperiments())
    } catch (cause) {
      setError(messageFromError(cause))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void refresh() }, [])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSaving(true)
    setError(null)
    setNotice(null)
    try {
      const saved = await createExperiment(draft)
      setExperiments((current) => [saved, ...current])
      setDraft(emptyDraft)
      setNotice('Experiment record saved to the project database.')
    } catch (cause) {
      setError(messageFromError(cause))
    } finally {
      setSaving(false)
    }
  }

  async function handleDelete(experiment: ResearchExperiment) {
    if (!window.confirm(`Delete the experiment "${experiment.name}"?`)) return
    setError(null)
    try {
      await deleteExperiment(experiment.id)
      setExperiments((current) => current.filter((item) => item.id !== experiment.id))
      setNotice('Experiment record deleted.')
    } catch (cause) {
      setError(messageFromError(cause))
    }
  }

  return (
    <main className="page-shell experiments-page">
      <div className="page-heading">
        <p className="eyebrow accent-label">RESEARCH / EXPERIMENT LOG</p>
        <h2>Make each run<br /><em>reproducible.</em></h2>
        <p>Record a research question, hypothesis, setup, and observations alongside your analysis and training workflow.</p>
      </div>

      <div className="experiment-layout">
        <form className="experiment-form" onSubmit={(event) => void handleSubmit(event)}>
          <div className="dataset-section-heading">
            <div><p className="eyebrow">NEW RESEARCH RECORD</p><h3>Describe the experiment</h3></div>
          </div>
          <label className="experiment-field">
            Experiment name
            <input
              value={draft.name}
              onChange={(event) => setDraft({ ...draft, name: event.target.value })}
              maxLength={120}
              minLength={3}
              required
              placeholder="e.g. Reliability-aware fusion baseline"
            />
          </label>
          <label className="experiment-field">
            Research question
            <textarea
              value={draft.research_question}
              onChange={(event) => setDraft({ ...draft, research_question: event.target.value })}
              maxLength={2000}
              minLength={10}
              required
              rows={3}
              placeholder="What are you trying to investigate?"
            />
          </label>
          <label className="experiment-field">
            Hypothesis
            <textarea
              value={draft.hypothesis}
              onChange={(event) => setDraft({ ...draft, hypothesis: event.target.value })}
              maxLength={2000}
              minLength={5}
              required
              rows={3}
              placeholder="State the expected outcome before reviewing results."
            />
          </label>
          <label className="experiment-field">
            Setup and configuration
            <textarea
              value={draft.setup}
              onChange={(event) => setDraft({ ...draft, setup: event.target.value })}
              maxLength={4000}
              rows={3}
              placeholder="Dataset, model settings, split, or comparison details"
            />
          </label>
          <label className="experiment-field">
            Record status
            <select
              value={draft.status}
              onChange={(event) => setDraft({ ...draft, status: event.target.value === 'completed' ? 'completed' : 'planned' })}
            >
              <option value="planned">Planned</option>
              <option value="completed">Completed</option>
            </select>
          </label>
          <label className="experiment-field">
            Observations
            <textarea
              value={draft.observations}
              onChange={(event) => setDraft({ ...draft, observations: event.target.value })}
              maxLength={4000}
              rows={3}
              placeholder="Optional notes. Do not enter unmeasured metrics as results."
            />
          </label>
          <button className="analyze-button" type="submit" disabled={saving}>
            <span>{saving ? 'Saving record…' : 'Save experiment'}</span><span className="button-arrow">-&gt;</span>
          </button>
        </form>

        <section className="experiment-log" aria-live="polite">
          <div className="dataset-section-heading">
            <div><p className="eyebrow">PERSISTED RECORDS</p><h3>Experiment history</h3></div>
            <button type="button" className="history-refresh" onClick={() => void refresh()} disabled={loading}>
              Refresh
            </button>
          </div>
          {error && <p className="error-banner" role="alert">{error}</p>}
          {notice && <p className="dataset-notice" role="status">{notice}</p>}
          {loading ? <p className="experiment-empty">Loading experiment records…</p> : experiments.length ? (
            <div className="experiment-list">
              {experiments.map((experiment) => (
                <article className="experiment-card" key={experiment.id}>
                  <div className="experiment-card-heading">
                    <div><p className="eyebrow">{formatTimestamp(experiment.timestamp)}</p><h4>{experiment.name}</h4></div>
                    <div className="experiment-card-actions">
                      <span className={`experiment-status experiment-status-${experiment.results.status}`}>
                        {experiment.results.status}
                      </span>
                      <button type="button" className="experiment-delete" onClick={() => void handleDelete(experiment)} aria-label={`Delete ${experiment.name}`}>
                        Delete
                      </button>
                    </div>
                  </div>
                  <p className="experiment-label">Research question</p>
                  <p>{experiment.config.research_question}</p>
                  <p className="experiment-label">Hypothesis</p>
                  <p>{experiment.config.hypothesis}</p>
                  {experiment.config.setup && <>
                    <p className="experiment-label">Setup</p><p>{experiment.config.setup}</p>
                  </>}
                  {experiment.results.observations && <>
                    <p className="experiment-label">Observations</p><p>{experiment.results.observations}</p>
                  </>}
                  <small className="experiment-id">Record ID: {experiment.id}</small>
                </article>
              ))}
            </div>
          ) : (
            <div className="experiment-empty">
              <strong>No experiments recorded yet.</strong>
              <p>Start by documenting a hypothesis, or prepare a labeled dataset before training.</p>
              <Link to="/datasets" className="text-link">Open dataset workspace <span>-&gt;</span></Link>
            </div>
          )}
        </section>
      </div>
      <div className="training-notice">
        <strong>Research integrity:</strong> These entries are researcher-authored notes. The page does not calculate or claim measured accuracy; use the held-out training report and independent labeled evaluation for quantitative results.
      </div>
    </main>
  )
}
