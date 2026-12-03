import { useState, useEffect, useRef } from 'react';
import { enhanceText, fetchSampleFile, fetchSampleManifest } from '../api/client';

interface Props {
  onAnalyze: (params: {
    image?: File | null;
    text?: string;
    audio?: File | null;
    video?: File | null;
    document?: File | null;
  }) => void;
  loading: boolean;
}

export default function UploadCenter({ onAnalyze, loading }: Props) {
  const [image, setImage] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [video, setVideo] = useState<File | null>(null);
  const [docFile, setDocFile] = useState<File | null>(null);
  const [text, setText] = useState('');
  const [enhancing, setEnhancing] = useState(false);
  const [enhancedResult, setEnhancedResult] = useState<{
    cleaned_text: string;
    original_text: string;
    keywords: string[];
    entities: Record<string, unknown>;
  } | null>(null);
  const [activePreset, setActivePreset] = useState<string>('cricket');
  const [loadingPack, setLoadingPack] = useState(false);
  const [packStatus, setPackStatus] = useState<string | null>(null);
  const docInputRef = useRef<HTMLInputElement>(null);

  const hasAnyInput = !!(image || audio || video || text.trim() || docFile);
  const activeCount = [image, audio, video, text.trim() ? text : null, docFile].filter(Boolean).length;

  function loadPreset(presetKey: string) {
    setActivePreset(presetKey);
    setEnhancedResult(null);
    setPackStatus(null);
    if (presetKey === 'cricket') {
      setText(
        'Dhoni hit the ball with high precision as a helicopter shot, and was seen running between the stumps towards the crease to secure the score in the stadium, while the catch was missed in the outfield allowing the ball to clear the boundary for a decisive six.'
      );
    } else if (presetKey === 'medical') {
      setText(
        'Patient admitted with acute thoracic blunt trauma displaying sudden dyspnea, wheezing respiratory sounds, oxygen saturation at 88%, and CT scan confirming a 5th-rib fracture before oxygenation therapy stabilized vitals.'
      );
    } else if (presetKey === 'vehicle') {
      setText(
        'Autonomous vehicle cruising at 45 km/h detected an unexpected pedestrian entering the zebra crossing, immediately triggering emergency ABS acoustic braking and controlled evasive deceleration to stop safely 1.8m before impact.'
      );
    } else if (presetKey === 'disaster') {
      setText(
        'Reconnaissance drone surveyed the flood disaster sector, using thermal infrared imaging to locate three stranded survivors on a rooftop, verifying distress radio acoustic beacons, and dispatching amphibious evacuation routes.'
      );
    }
  }

  async function loadFullSamplePack(presetKey: string = activePreset) {
    setLoadingPack(true);
    setPackStatus(null);
    loadPreset(presetKey);
    try {
      const manifest = await fetchSampleManifest();
      const scenario = manifest.find((s) => s.id === presetKey) || manifest[0];
      if (!scenario) {
        setPackStatus('Sample manifest is empty on server.');
        return;
      }
      setActivePreset(scenario.id);
      if (scenario.preset_text) {
        setText(scenario.preset_text);
      }

      const imgEntry = scenario.files.find((f) => ['.png', '.jpg', '.jpeg'].includes(f.extension));
      const audEntry = scenario.files.find((f) => ['.wav', '.mp3', '.m4a'].includes(f.extension));
      const vidEntry = scenario.files.find((f) => ['.mp4', '.avi', '.mov'].includes(f.extension));
      const docEntry =
        scenario.files.find((f) => f.extension === '.csv') ||
        scenario.files.find((f) => ['.json', '.jsonl', '.pdf'].includes(f.extension));

      const [imgFile, audFile, vidFile, loadedDoc] = await Promise.all([
        imgEntry ? fetchSampleFile(imgEntry.url, imgEntry.name) : Promise.resolve(null),
        audEntry ? fetchSampleFile(audEntry.url, audEntry.name) : Promise.resolve(null),
        vidEntry ? fetchSampleFile(vidEntry.url, vidEntry.name) : Promise.resolve(null),
        docEntry ? fetchSampleFile(docEntry.url, docEntry.name) : Promise.resolve(null),
      ]);

      setImage(imgFile);
      setAudio(audFile);
      setVideo(vidFile);
      setDocFile(loadedDoc);
      const count = [imgFile, audFile, vidFile, loadedDoc, scenario.preset_text].filter(Boolean).length;
      setPackStatus(`✓ Loaded ${count}/5 modalities for ${scenario.title}`);
    } catch {
      setPackStatus('Could not load sample pack — text preset loaded.');
    } finally {
      setLoadingPack(false);
    }
  }

  function clearAll() {
    setImage(null);
    setAudio(null);
    setVideo(null);
    setDocFile(null);
    setText('');
    setEnhancedResult(null);
    setPackStatus(null);
  }

  async function handleEnhanceText() {
    if (!text.trim()) return;
    setEnhancing(true);
    try {
      const res = await enhanceText(text);
      setEnhancedResult(res);
    } catch {
      // silent
    } finally {
      setEnhancing(false);
    }
  }

  return (
    <div className="upload-panel">
      {/* Panel heading */}
      <div className="panel-heading">
        <div>
          <p className="eyebrow">01 / MULTIMODAL INPUT LAYER</p>
          <h2>Build your analysis</h2>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
            Domain:
          </span>
          {/* Domain preset buttons */}
          {[
            { key: 'cricket',  emoji: '🏏', label: 'Sports',     color: '#818cf8', bg: 'rgba(99,102,241,0.15)',  border: 'rgba(99,102,241,0.4)'  },
            { key: 'medical',  emoji: '🏥', label: 'Healthcare', color: '#f472b6', bg: 'rgba(236,72,153,0.15)', border: 'rgba(236,72,153,0.4)'  },
            { key: 'vehicle',  emoji: '🚗', label: 'Transport',  color: '#facc15', bg: 'rgba(234,179,8,0.15)',  border: 'rgba(234,179,8,0.4)'   },
            { key: 'disaster', emoji: '🛡️', label: 'Disaster',   color: '#34d399', bg: 'rgba(16,185,129,0.15)', border: 'rgba(16,185,129,0.4)'  },
          ].map(({ key, emoji, label, color, bg, border }) => (
            <button
              key={key}
              type="button"
              onClick={() => loadPreset(key)}
              style={{
                fontSize: '0.7rem', padding: '0.22rem 0.55rem',
                background: activePreset === key ? bg : 'rgba(255,255,255,0.03)',
                border: `1px solid ${activePreset === key ? border : 'rgba(99,102,241,0.15)'}`,
                color: activePreset === key ? color : 'var(--text-muted)',
                borderRadius: '6px', cursor: 'pointer', fontWeight: 600,
                transition: 'all .2s',
              }}
            >
              {emoji} {label}
            </button>
          ))}
          <button
            type="button"
            disabled={loadingPack}
            onClick={() => void loadFullSamplePack(activePreset)}
            style={{
              fontSize: '0.72rem',
              padding: '0.26rem 0.65rem',
              background: 'linear-gradient(135deg, rgba(16,185,129,0.22), rgba(59,130,246,0.22))',
              border: '1px solid rgba(16,185,129,0.45)',
              color: '#6ee7b7',
              borderRadius: '6px',
              cursor: loadingPack ? 'wait' : 'pointer',
              fontWeight: 700,
              letterSpacing: '0.02em',
            }}
            title="Fetch real Image, Audio, Video, Dataset & Text files for this scenario"
          >
            {loadingPack ? '⏳ Loading Pack...' : '⚡ Load Sample Pack'}
          </button>
          {hasAnyInput && (
            <button
              type="button"
              onClick={clearAll}
              style={{ fontSize: '0.7rem', padding: '0.22rem 0.45rem', background: 'transparent', border: '1px solid var(--border)', color: 'var(--text-muted)', borderRadius: '6px', cursor: 'pointer' }}
            >
              ✕ Reset
            </button>
          )}
          <span className="input-count">{activeCount}/5</span>
        </div>
      </div>

      {packStatus && (
        <div style={{
          marginBottom: '0.6rem',
          padding: '0.4rem 0.7rem',
          borderRadius: '6px',
          background: 'rgba(16, 185, 129, 0.1)',
          border: '1px solid rgba(16, 185, 129, 0.3)',
          color: '#6ee7b7',
          fontSize: '0.74rem',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
        }}>
          <span>{packStatus}</span>
          <button type="button" onClick={() => setPackStatus(null)} style={{ background: 'transparent', border: 'none', color: '#6ee7b7', cursor: 'pointer' }}>✕</button>
        </div>
      )}

      {/* Modality grid — 2×3 layout (last row spans) */}
      <div className="modality-grid">
        <ImageField file={image} onChange={setImage} />
        <AudioField file={audio} onChange={setAudio} />
        <VideoField file={video} onChange={setVideo} />

        {/* Text field */}
        <div className="text-field text-field-mod">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.3rem' }}>
            <label style={{ margin: 0 }}>
              <span className="field-icon">T</span>
              &nbsp;Text Description
            </label>
            <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
              {text.length} chars · {text.trim() ? text.trim().split(/\s+/).length : 0} words
            </span>
          </div>
          <textarea
            className="text-input"
            placeholder="Type event description, commentary, or observational text..."
            value={text}
            onChange={(e) => { setText(e.target.value); if (enhancedResult) setEnhancedResult(null); }}
            style={{ minHeight: '80px' }}
          />
          {text.trim().length > 5 && (
            <div style={{ marginTop: '0.3rem', display: 'flex', justifyContent: 'flex-end' }}>
              <button
                type="button"
                disabled={enhancing}
                onClick={handleEnhanceText}
                style={{
                  fontSize: '0.7rem', padding: '0.18rem 0.5rem',
                  background: 'rgba(99,102,241,0.12)', border: '1px solid rgba(99,102,241,0.3)',
                  color: '#a5b4fc', borderRadius: '5px', cursor: enhancing ? 'wait' : 'pointer',
                }}
              >
                {enhancing ? '✨ Analyzing...' : '✨ Clean & Fix Text'}
              </button>
            </div>
          )}
          {enhancedResult && (
            <div style={{ marginTop: '0.4rem', padding: '0.45rem 0.6rem', background: 'rgba(10,18,40,0.8)', border: '1px solid var(--border)', borderRadius: '6px', fontSize: '0.73rem' }}>
              {enhancedResult.cleaned_text !== enhancedResult.original_text ? (
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span style={{ color: 'var(--neon-green)', fontWeight: 600 }}>✓ Corrections Applied</span>
                    <button
                      type="button"
                      onClick={() => { setText(enhancedResult.cleaned_text); setEnhancedResult(null); }}
                      style={{ padding: '0.1rem 0.4rem', fontSize: '0.68rem', background: 'var(--neon-green)', color: '#0f172a', border: 'none', borderRadius: '4px', cursor: 'pointer', fontWeight: 700 }}
                    >
                      Apply
                    </button>
                  </div>
                  <p style={{ margin: '0.2rem 0 0', color: 'var(--text-secondary)', fontStyle: 'italic' }}>
                    "{enhancedResult.cleaned_text}"
                  </p>
                </div>
              ) : (
                <span style={{ color: 'var(--text-secondary)' }}>✓ Text looks clean — no typos detected.</span>
              )}
              {enhancedResult.keywords?.length > 0 && (
                <div style={{ marginTop: '0.3rem', display: 'flex', flexWrap: 'wrap', gap: '0.2rem' }}>
                  <span style={{ color: 'var(--text-muted)', fontSize: '0.68rem' }}>Keywords:</span>
                  {enhancedResult.keywords.slice(0, 8).map((kw, i) => (
                    <span key={i} style={{ padding: '0.04rem 0.28rem', background: 'rgba(99,102,241,0.15)', color: '#a5b4fc', borderRadius: '3px', fontSize: '0.67rem' }}>
                      {kw}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Document / Dataset field — full width below the grid */}
      <div
        className={`file-field document-field${docFile ? ' has-file' : ''}`}
        style={{ marginTop: '10px', minHeight: '72px', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setDocFile(f); }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div className="file-label">
            <span className="field-icon">📄</span>
            &nbsp;Document / Dataset&nbsp;
            <span style={{ color: 'var(--accent-teal)', fontSize: '0.68rem', fontWeight: 400, letterSpacing: 0 }}>
              .csv · .json · .jsonl · .txt · .pdf
            </span>
          </div>
          {docFile && (
            <button className="clear-file" onClick={() => { setDocFile(null); if (docInputRef.current) docInputRef.current.value = ''; }}>✕</button>
          )}
        </div>
        <div className="file-drop" onClick={() => docInputRef.current?.click()} style={{ marginTop: '8px' }}>
          <span style={{ color: docFile ? 'var(--neon-green)' : 'var(--text-muted)' }}>
            {docFile ? `📄 ${docFile.name}  (${(docFile.size / 1024).toFixed(1)} KB)` : 'Drop a dataset or document here, or click to browse'}
          </span>
          <span className="file-action">{docFile ? '✓ LOADED' : 'BROWSE +'}</span>
        </div>
        <input
          ref={docInputRef}
          type="file"
          accept=".csv,.json,.jsonl,.txt,.pdf"
          className="hidden"
          onChange={(e) => { const f = e.target.files?.[0] || null; setDocFile(f); }}
        />
      </div>

      {/* Analyze button */}
      <button
        disabled={!hasAnyInput || loading}
        onClick={() => onAnalyze({ image, audio, video, text, document: docFile })}
        className="analyze-button"
      >
        <span>
          {loading
            ? '⚡ Running Reliability-Aware Adaptive Fusion...'
            : `🚀 Run Multimodal Analysis  (${activeCount} / 5 Modalities)`}
        </span>
        <span className="button-arrow">→</span>
      </button>

      {!hasAnyInput && (
        <p className="input-hint">
          Upload any combination of Image, Audio, Video, Text, or Dataset/Document. The adaptive fusion layer handles partial modalities intelligently.
        </p>
      )}
    </div>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function ImageField({ file, onChange }: { file: File | null; onChange: (f: File | null) => void }) {
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div
      className={`file-field image-field${file ? ' has-file' : ''}${dragging ? ' is-dragging' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files[0]) onChange(e.dataTransfer.files[0]); }}
    >
      <div className="file-label"><span className="field-icon">🖼</span>&nbsp;Image (JPG/PNG)</div>
      {preview && (
        <div style={{ marginBottom: '0.4rem', textAlign: 'center' }}>
          <img src={preview} alt="Upload preview" style={{ maxHeight: '76px', maxWidth: '100%', borderRadius: '6px', objectFit: 'contain' }} />
        </div>
      )}
      <label className="file-drop" htmlFor="upload-image">
        <span className="truncate">{file ? `${file.name} (${formatBytes(file.size)})` : 'Drop or browse photo'}</span>
        {!file && <span className="file-action">BROWSE +</span>}
      </label>
      <input id="upload-image" type="file" accept="image/*" className="hidden" onChange={(e) => onChange(e.target.files?.[0] ?? null)} />
      {file && <button type="button" className="file-action clear-file" onClick={() => onChange(null)}>REMOVE</button>}
    </div>
  );
}

function AudioField({ file, onChange }: { file: File | null; onChange: (f: File | null) => void }) {
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div
      className={`file-field audio-field${file ? ' has-file' : ''}${dragging ? ' is-dragging' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files[0]) onChange(e.dataTransfer.files[0]); }}
    >
      <div className="file-label"><span className="field-icon">🎵</span>&nbsp;Audio (MP3/WAV)</div>
      {preview && (
        <div style={{ marginBottom: '0.35rem' }}>
          <audio controls src={preview} style={{ width: '100%', height: '28px' }} />
        </div>
      )}
      <label className="file-drop" htmlFor="upload-audio">
        <span className="truncate">{file ? `${file.name} (${formatBytes(file.size)})` : 'Drop or browse commentary'}</span>
        {!file && <span className="file-action">BROWSE +</span>}
      </label>
      <input id="upload-audio" type="file" accept="audio/*" className="hidden" onChange={(e) => onChange(e.target.files?.[0] ?? null)} />
      {file && <button type="button" className="file-action clear-file" onClick={() => onChange(null)}>REMOVE</button>}
    </div>
  );
}

function VideoField({ file, onChange }: { file: File | null; onChange: (f: File | null) => void }) {
  const [dragging, setDragging] = useState(false);

  return (
    <div
      className={`file-field video-field${file ? ' has-file' : ''}${dragging ? ' is-dragging' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files[0]) onChange(e.dataTransfer.files[0]); }}
    >
      <div className="file-label"><span className="field-icon">🎬</span>&nbsp;Video (MP4/AVI/MOV)</div>
      <label className="file-drop" htmlFor="upload-video">
        <span className="truncate">{file ? `${file.name} (${formatBytes(file.size)})` : 'Drop or browse match video'}</span>
        {!file && <span className="file-action">BROWSE +</span>}
      </label>
      <input id="upload-video" type="file" accept="video/*" className="hidden" onChange={(e) => onChange(e.target.files?.[0] ?? null)} />
      {file && <button type="button" className="file-action clear-file" onClick={() => onChange(null)}>REMOVE</button>}
    </div>
  );
}
