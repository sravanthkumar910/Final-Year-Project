import { reportDownloadUrl } from '../api/client'
import type { AnalysisResult } from '../types/api'

export default function HistoryList({
  items,
  onSelect,
}: {
  items: AnalysisResult[]
  onSelect: (r: AnalysisResult) => void
}) {
  if (items.length === 0) {
    return <p className="empty-history">No analyses yet. Your completed runs will appear here.</p>
  }
  return (
    <div className="space-y-2">
      {items.map((r) => (
        <div key={r.id} className="history-item">
          <button
            type="button"
            className="history-select"
            onClick={() => onSelect(r)}
            aria-label={`Open ${r.prediction} analysis from ${new Date(r.timestamp).toLocaleString()}`}
          >
            <span className="history-prediction">{r.prediction}</span>
            <span className="history-confidence">{Math.round(r.confidence * 100)}%</span>
            <span className="history-modalities">{r.available_modalities.join(' / ')}</span>
          </button>
          <div className="flex items-center gap-2">
            <span className="history-time">{new Date(r.timestamp).toLocaleTimeString()}</span>
            {r.report_path && (
              <a
                href={reportDownloadUrl(r.id)}
                download
                onClick={(e) => e.stopPropagation()}
                className="history-pdf"
              >
                PDF
              </a>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}
