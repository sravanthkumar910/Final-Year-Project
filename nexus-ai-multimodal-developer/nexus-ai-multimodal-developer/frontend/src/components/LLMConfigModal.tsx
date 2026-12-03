import { useEffect, useState } from 'react';
import { configureLLM, fetchLLMStatus } from '../api/client';

interface LLMStatusData {
  available: boolean;
  configured: boolean;
  backend: string;
  model: string;
  provider_name: string;
  supported_models: string[];
  note: string;
}

interface Props {
  isOpen: boolean;
  onClose: () => void;
  onConfigChanged?: (status: LLMStatusData) => void;
}

export default function LLMConfigModal({ isOpen, onClose, onConfigChanged }: Props) {
  const [status, setStatus] = useState<LLMStatusData | null>(null);
  const [backend, setBackend] = useState('gemini');
  const [model, setModel] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [baseUrl, setBaseUrl] = useState('');
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ type: 'success' | 'error'; message: string } | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setFeedback(null);
    fetchLLMStatus()
      .then((data) => {
        setStatus(data);
        setBackend(data.backend || 'gemini');
        setModel(data.model || '');
      })
      .catch((err) => {
        setFeedback({ type: 'error', message: 'Failed to query LLM engine status: ' + err.message });
      });
  }, [isOpen]);

  if (!isOpen) return null;

  async function handleSave(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setFeedback(null);
    try {
      const res = await configureLLM({
        backend,
        model: model.trim(),
        api_key: apiKey.trim(),
        base_url: baseUrl.trim(),
      });
      const updated = await fetchLLMStatus();
      setStatus(updated);
      setApiKey(''); // clear sensitive field from local state
      setFeedback({ type: 'success', message: res.message || 'LLM runtime configuration applied successfully.' });
      if (onConfigChanged) onConfigChanged(updated);
    } catch (err: any) {
      setFeedback({
        type: 'error',
        message: err?.response?.data?.detail || err?.message || 'Configuration update failed.',
      });
    } finally {
      setSaving(false);
    }
  }

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        backgroundColor: 'rgba(0, 0, 0, 0.75)',
        backdropFilter: 'blur(4px)',
        zIndex: 9999,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '1.5rem',
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        style={{
          width: '100%',
          maxWidth: '560px',
          background: '#181b1d',
          border: '1px solid #35393b',
          borderRadius: '8px',
          boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.7)',
          padding: '1.75rem',
          color: '#f3f0e9',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem' }}>
          <div>
            <p className="eyebrow" style={{ color: '#f0a67a', margin: '0 0 4px' }}>AI ENGINE CONTROL</p>
            <h2 style={{ margin: 0, fontSize: '1.25rem', fontFamily: 'Georgia, serif' }}>LLM Runtime Configuration</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            style={{
              background: 'transparent',
              border: 'none',
              color: '#8c9290',
              fontSize: '1.25rem',
              cursor: 'pointer',
              padding: '0.25rem 0.5rem',
            }}
          >
            ✕
          </button>
        </div>

        {/* Current status banner */}
        <div
          style={{
            padding: '0.75rem 1rem',
            borderRadius: '6px',
            marginBottom: '1.25rem',
            fontSize: '0.82rem',
            background: status?.configured ? 'rgba(16, 185, 129, 0.1)' : 'rgba(240, 166, 122, 0.1)',
            border: `1px solid ${status?.configured ? 'rgba(16, 185, 129, 0.3)' : 'rgba(240, 166, 122, 0.3)'}`,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span>
              <strong>Active Backend:</strong> {status?.provider_name || 'Detecting...'}
            </span>
            <span
              style={{
                color: status?.configured ? '#89c5a0' : '#f0a67a',
                fontSize: '0.75rem',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                fontWeight: 700,
              }}
            >
              ● {status?.configured ? 'Configured' : 'Fallback Engine'}
            </span>
          </div>
          <p style={{ margin: '0.35rem 0 0', color: '#989d9a', fontSize: '0.76rem' }}>
            {status?.note || 'Deterministic rule-based narrative engine active when cloud API keys are unset.'}
          </p>
        </div>

        {feedback && (
          <div
            style={{
              padding: '0.65rem 0.85rem',
              borderRadius: '4px',
              marginBottom: '1rem',
              fontSize: '0.8rem',
              background: feedback.type === 'success' ? 'rgba(16, 185, 129, 0.15)' : 'rgba(239, 68, 68, 0.15)',
              border: `1px solid ${feedback.type === 'success' ? '#10b981' : '#ef4444'}`,
              color: feedback.type === 'success' ? '#86efac' : '#fca5a5',
            }}
          >
            {feedback.message}
          </div>
        )}

        <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', color: '#aeb3af', marginBottom: '0.35rem' }}>
              Select LLM Backend Provider
            </label>
            <select
              value={backend}
              onChange={(e) => {
                setBackend(e.target.value);
                if (e.target.value === 'gemini') setModel('gemini-2.5-flash');
                else if (e.target.value === 'openai') setModel('gpt-4o-mini');
                else if (e.target.value === 'ollama') {
                  setModel('llama3');
                  setBaseUrl('http://localhost:11434');
                } else setModel('');
              }}
              style={{
                width: '100%',
                padding: '0.55rem 0.75rem',
                background: '#131617',
                border: '1px solid #35393b',
                color: '#eeeae2',
                borderRadius: '4px',
                fontSize: '0.85rem',
              }}
            >
              <option value="gemini">Google Gemini (Recommended — Gemini 2.5 Flash / Pro)</option>
              <option value="openai">OpenAI / Compatible Endpoint (GPT-4o, vLLM, DeepSeek)</option>
              <option value="ollama">Ollama Local LLM (Llama 3, Mistral, Gemma)</option>
              <option value="deterministic">Deterministic Grounded Fallback (Offline, Zero-Cost)</option>
            </select>
          </div>

          {backend !== 'deterministic' && (
            <>
              <div>
                <label style={{ display: 'block', fontSize: '0.78rem', color: '#aeb3af', marginBottom: '0.35rem' }}>
                  Model Identifier
                </label>
                <input
                  type="text"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder={
                    backend === 'gemini'
                      ? 'gemini-2.5-flash or gemini-2.5-pro'
                      : backend === 'ollama'
                      ? 'llama3 or mistral'
                      : 'gpt-4o-mini'
                  }
                  style={{
                    width: '100%',
                    padding: '0.55rem 0.75rem',
                    background: '#131617',
                    border: '1px solid #35393b',
                    color: '#eeeae2',
                    borderRadius: '4px',
                    fontSize: '0.85rem',
                  }}
                />
              </div>

              {backend !== 'ollama' && (
                <div>
                  <label style={{ display: 'block', fontSize: '0.78rem', color: '#aeb3af', marginBottom: '0.35rem' }}>
                    API Key (Leave blank to keep existing environment key)
                  </label>
                  <input
                    type="password"
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="Enter API key (e.g. AIzaSy... or sk-...)"
                    style={{
                      width: '100%',
                      padding: '0.55rem 0.75rem',
                      background: '#131617',
                      border: '1px solid #35393b',
                      color: '#eeeae2',
                      borderRadius: '4px',
                      fontSize: '0.85rem',
                    }}
                  />
                </div>
              )}

              {backend === 'ollama' && (
                <div>
                  <label style={{ display: 'block', fontSize: '0.78rem', color: '#aeb3af', marginBottom: '0.35rem' }}>
                    Ollama Base URL
                  </label>
                  <input
                    type="text"
                    value={baseUrl}
                    onChange={(e) => setBaseUrl(e.target.value)}
                    placeholder="http://localhost:11434"
                    style={{
                      width: '100%',
                      padding: '0.55rem 0.75rem',
                      background: '#131617',
                      border: '1px solid #35393b',
                      color: '#eeeae2',
                      borderRadius: '4px',
                      fontSize: '0.85rem',
                    }}
                  />
                </div>
              )}
            </>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '0.75rem', marginTop: '0.75rem' }}>
            <button
              type="button"
              onClick={onClose}
              style={{
                padding: '0.5rem 1rem',
                background: 'transparent',
                border: '1px solid #444744',
                color: '#d2d4cf',
                borderRadius: '4px',
                fontSize: '0.82rem',
                cursor: 'pointer',
              }}
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              style={{
                padding: '0.5rem 1.25rem',
                background: '#f0a67a',
                border: 'none',
                color: '#111315',
                fontWeight: 700,
                borderRadius: '4px',
                fontSize: '0.82rem',
                cursor: saving ? 'not-allowed' : 'pointer',
                opacity: saving ? 0.6 : 1,
              }}
            >
              {saving ? 'Testing & Applying...' : 'Apply Configuration'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

