interface Props {
  label: string
  value: number // 0..1
  colorClass?: string
}

export default function ScoreBar({ label, value, colorClass = 'bg-nexus-accent' }: Props) {
  const pct = Math.round(value * 100)
  return (
    <div className="mb-2">
      <div className="flex justify-between text-xs text-slate-400 mb-1">
        <span className="capitalize">{label}</span>
        <span>{pct}%</span>
      </div>
      <div className="w-full h-2 rounded bg-nexus-border overflow-hidden">
        <div className={`h-full ${colorClass}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}
