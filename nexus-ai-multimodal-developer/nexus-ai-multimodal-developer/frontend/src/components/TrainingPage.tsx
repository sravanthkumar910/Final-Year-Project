import { isAxiosError } from 'axios'
import { useEffect, useState, type FormEvent } from 'react'
import { fetchDatasets, fetchTrainingStatus, startTraining } from '../api/client'
import type { DatasetInventory, TrainingRun } from '../types/api'

function errorMessage(error: unknown, fallback: string) {
  return isAxiosError<{ detail?: string }>(error)
    ? error.response?.data?.detail ?? error.message
    : error instanceof Error ? error.message : fallback
}

export default function TrainingPage() {
  const [inventory, setInventory] = useState<DatasetInventory | null>(null)
  const [dataset, setDataset] = useState('synthetic')
  const [epochs, setEpochs] = useState(3)
  const [batchSize, setBatchSize] = useState(8)
  const [learningRate, setLearningRate] = useState(0.0001)
  const [run, setRun] = useState<TrainingRun | null>(null)
  const [loadingDatasets, setLoadingDatasets] = useState(true)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetchDatasets()
      .then(setInventory)
      .catch((cause: unknown) => setError(errorMessage(cause, 'Could not load available datasets.')))
      .finally(() => setLoadingDatasets(false))
  }, [])

  useEffect(() => {
    if (!run?.id || !['queued', 'running'].includes(run.status)) return
    const timer = window.setInterval(() => {
      fetchTrainingStatus(run.id)
        .then(setRun)
        .catch((cause: unknown) => setError(errorMessage(cause, 'Could not refresh training status.')))
    }, 1500)
    return () => window.clearInterval(timer)
  }, [run?.id, run?.status])

  async function handleStart(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setStarting(true)
    setError(null)
    try {
      const created = await startTraining({ epochs, batch_size: batchSize, learning_rate: learningRate, dataset })
      setRun(created)
    } catch (cause) {
      setError(errorMessage(cause, 'Could not start training.'))
    } finally {
      setStarting(false)
    }
  }

  const terminal = run && ['completed', 'failed'].includes(run.status)
  const currentEpoch = run?.epoch ?? 0
  const progress = run?.config.epochs ? Math.min(100, Math.round(currentEpoch / run.config.epochs * 100)) : 0
  const metrics = run?.metrics && !Array.isArray(run.metrics) ? run.metrics as Record<string, unknown> : null
  const finalMetrics = metrics?.validation as Record<string, unknown> | undefined

  return (
    <main className="page-shell training-page">
      <div className="page-heading">
        <p className="eyebrow accent-label">MODEL DEVELOPMENT / TRAINING</p>
        <h2>Train and<br /><em>validate.</em></h2>
        <p>Run a synthetic pipeline smoke test or train on staged labeled data with a held-out validation split.</p>
      </div>

      <div className="training-layout">
        <form className="training-config" onSubmit={(event) => void handleStart(event)}>
          <div className="dataset-section-heading"><div><p className="eyebrow">RUN CONFIGURATION</p><h3>Training parameters</h3></div></div>
          <label className="training-field">Dataset
            <select value={dataset} onChange={(event) => setDataset(event.target.value)} disabled={starting || Boolean(run && !terminal)}>
              <option value="synthetic">Synthetic smoke test (no checkpoint)</option>
              {inventory?.training_files?.map((file) => <option value={file.filename} key={file.filename}>{file.filename}</option>)}
            </select>
            {loadingDatasets && <small>Loading staged datasets…</small>}
          </label>
          <div className="training-number-grid">
            <label className="training-field">Epochs<input type="number" min="1" max="1000" value={epochs} onChange={(event) => setEpochs(Number(event.target.value))} disabled={starting || Boolean(run && !terminal)} /></label>
            <label className="training-field">Batch size<input type="number" min="1" max="512" value={batchSize} onChange={(event) => setBatchSize(Number(event.target.value))} disabled={starting || Boolean(run && !terminal)} /></label>
          </div>
          <label className="training-field">Learning rate<input type="number" min="0.000001" max="1" step="0.00001" value={learningRate} onChange={(event) => setLearningRate(Number(event.target.value))} disabled={starting || Boolean(run && !terminal)} /></label>
          <button className="analyze-button" type="submit" disabled={starting || Boolean(run && !terminal) || epochs < 1 || batchSize < 1 || learningRate <= 0}>
            <span>{starting ? 'Starting training…' : run && !terminal ? 'Training in progress' : 'Start training run'}</span><span className="button-arrow">-&gt;</span>
          </button>
          {dataset === 'synthetic' && <p className="training-note">Synthetic runs verify the trainable pipeline but do not save or replace the inference checkpoint.</p>}
          {dataset !== 'synthetic' && <p className="training-note">Labeled runs evaluate on a deterministic held-out split and load the best checkpoint into live inference when complete.</p>}
        </form>

        <section className="training-run-panel" aria-live="polite">
          <div className="dataset-section-heading"><div><p className="eyebrow">RUN MONITOR</p><h3>{run ? `Run ${run.id.slice(0, 8)}` : 'No active run'}</h3></div>{run && <span className={`run-status status-${run.status}`}>{run.status}</span>}</div>
          {error && <p className="error-banner" role="alert">{error}</p>}
          {!run ? <div className="training-empty"><strong>Ready to train.</strong><p>Configure a run to see its lifecycle and validation output here.</p></div> : (
            <>
              <div className="training-progress-heading"><span>Epoch progress</span><strong>{currentEpoch} / {run.config.epochs ?? epochs}</strong></div>
              <div className="training-progress"><span style={{ width: `${progress}%` }} /></div>
              <p className="training-run-meta">Dataset: {run.config.dataset ?? dataset} · Batch size: {run.config.batch_size ?? batchSize}</p>
              {run.status === 'failed' && <p className="error-banner" role="alert">{String(metrics?.error ?? 'Training run failed. Check the backend logs for details.')}</p>}
              {run.status === 'completed' && (
                <div className="training-complete">
                  <strong>{run.config.dataset === 'synthetic' ? 'Smoke test complete' : 'Training complete'}</strong>
                  {finalMetrics ? <div className="training-metric-grid"><div><span>VALIDATION ACCURACY</span><strong>{typeof finalMetrics.accuracy === 'number' ? `${(finalMetrics.accuracy * 100).toFixed(1)}%` : '—'}</strong></div><div><span>MACRO F1</span><strong>{typeof finalMetrics.macro_f1 === 'number' ? `${(finalMetrics.macro_f1 * 100).toFixed(1)}%` : '—'}</strong></div><div><span>VALIDATION LOSS</span><strong>{typeof finalMetrics.loss === 'number' ? finalMetrics.loss.toFixed(4) : '—'}</strong></div></div> : <p>{run.config.dataset === 'synthetic' ? 'Synthetic metrics are smoke-test signals, not measured generalization performance.' : 'The run finished without a validation summary.'}</p>}
                  <button type="button" className="history-refresh" onClick={() => setRun(null)}>Configure another run</button>
                </div>
              )}
            </>
          )}
        </section>
      </div>
      <div className="training-notice"><strong>Research note:</strong> Validation metrics apply only to the held-out split of the selected labeled dataset. They are not a substitute for independent external evaluation.</div>
    </main>
  )
}
