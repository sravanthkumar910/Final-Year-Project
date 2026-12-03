import { useEffect, useRef, useState, type FormEvent } from 'react'
import { isAxiosError } from 'axios'
import { fetchDatasets, uploadDataset } from '../api/client'
import type { DatasetInventory } from '../types/api'

export default function DatasetPage() {
  const [inventory, setInventory] = useState<DatasetInventory | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  async function refreshInventory() {
    setLoading(true)
    setError(null)
    try {
      setInventory(await fetchDatasets())
    } catch (err) {
      setError(isAxiosError<{ detail?: string }>(err)
        ? err.response?.data?.detail ?? err.message
        : err instanceof Error ? err.message : 'Could not load the dataset inventory.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void refreshInventory() }, [])

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!selectedFile) return
    setUploading(true)
    setError(null)
    setNotice(null)
    try {
      const saved = await uploadDataset(selectedFile)
      setNotice(selectedFile.name.toLowerCase().endsWith('.zip')
        ? `${saved.filename} extracted to ${saved.path}. Its staged CSV, JSON, or JSONL files can now be selected on the Training page.`
        : `${saved.filename} uploaded to ${saved.path}. It can now be selected on the Training page.`)
      setSelectedFile(null)
      if (inputRef.current) inputRef.current.value = ''
      await refreshInventory()
    } catch (err) {
      setError(isAxiosError<{ detail?: string }>(err)
        ? err.response?.data?.detail ?? err.message
        : err instanceof Error ? err.message : 'Dataset upload failed.')
    } finally {
      setUploading(false)
    }
  }

  return (
    <main className="page-shell dataset-page">
      <div className="page-heading">
        <p className="eyebrow accent-label">DATA / PREPARATION</p>
        <h2>Dataset<br /><em>workspace.</em></h2>
        <p>Upload labeled examples, inspect staged files, and use the same dataset directly in the training and held-out evaluation workflow.</p>
      </div>

      <section className="dataset-upload-card">
        <div>
          <p className="eyebrow">ADD RESEARCH DATA</p>
          <h3>Upload labeled research data</h3>
          <p>Accepted file formats: CSV, JSON, JSONL and ZIP. Maximum file size: 200 MB.</p>
          {inventory && <div className="dataset-type-chips">{inventory.supported_types.map((type) => <span key={type}>{type}</span>)}</div>}
        </div>
        <form className="dataset-upload-form" onSubmit={(event) => void handleUpload(event)}>
          <input
            ref={inputRef}
            type="file"
            accept=".csv,.json,.jsonl,.zip"
            aria-label="Choose a dataset file"
            onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
          />
          {selectedFile && <span className="selected-dataset">{selectedFile.name} · {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</span>}
          <button className="analyze-button" type="submit" disabled={!selectedFile || uploading}>
            <span>{uploading ? 'Uploading dataset…' : 'Upload to raw data'}</span><span className="button-arrow">-&gt;</span>
          </button>
        </form>
      </section>

      {error && <p className="error-banner" role="alert">{error}</p>}
      {notice && <p className="dataset-notice" role="status">{notice}</p>}

      <section className="dataset-inventory">
        <div className="dataset-section-heading">
          <div><p className="eyebrow">PROJECT STORAGE</p><h3>Dataset inventory</h3></div>
          <button type="button" className="history-refresh" onClick={() => void refreshInventory()} disabled={loading}>Refresh ↻</button>
        </div>
        {loading ? <p className="dataset-empty">Loading dataset inventory…</p> : inventory ? (
          <div className="dataset-folder-grid">
            {inventory.folders.map((folder) => (
              <article className={`dataset-folder ${folder.name === 'raw' ? 'dataset-folder-primary' : ''}`} key={folder.name}>
                <span className="dataset-folder-icon">{folder.name === 'raw' ? '↓' : '▦'}</span>
                <span className="dataset-folder-name">{folder.name}</span>
                <strong>{folder.file_count}</strong>
                <small>{folder.file_count === 1 ? 'file staged' : 'files staged'}</small>
              </article>
            ))}
          </div>
        ) : <p className="dataset-empty">The inventory is unavailable until the API reconnects.</p>}
      </section>

      {inventory?.training_files?.length ? (
        <section className="staged-files-section">
          <div className="dataset-section-heading"><div><p className="eyebrow">LABELED INPUT</p><h3>Training-ready files</h3></div><span className="performance-total">{inventory.training_files.length} files</span></div>
          <div className="staged-file-list">{inventory.training_files.map((file) => (
            <article key={file.filename}><span className="staged-file-icon">DATA</span><strong>{file.filename}</strong><span>{(file.size_bytes / (1024 * 1024)).toFixed(2)} MB</span></article>
          ))}</div>
        </section>
      ) : null}
      <section className="dataset-schema">
        <p className="eyebrow">REQUIRED LABELS & COLUMNS</p>
        <p>Use labels <code>credible</code> and <code>needs_review</code>. Include a <code>label</code> column and at least one of <code>text</code>, <code>image</code>, <code>audio</code>, or <code>video</code>. Each class needs at least 10 records for held-out validation.</p>
        <p>Media columns contain paths relative to the dataset file. Upload a ZIP containing the labeled file and its referenced media in the same folder structure; the archive is safely extracted into <code>datasets/raw</code>.</p>
        {inventory && <p>Training-ready files: {inventory.training_files?.length ?? 0}. Uploaded ZIP contents appear here after extraction.</p>}
      </section>
    </main>
  )
}
