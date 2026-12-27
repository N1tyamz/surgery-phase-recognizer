import { motion, AnimatePresence } from 'motion/react'
import { Check, ChevronDown, ChevronRight, Clock, AlertCircle, Loader2, X } from 'lucide-react'
import { useState } from 'react'
import { PHASES } from '../data/constants'

/* --------------------------------------------------------------------------
   SegmentedGlassControl — inspired by affectUI Segmented Control + Motion
   Uses spring layoutId pill transition.
   -------------------------------------------------------------------------- */
interface SegmentedOption<T extends string> {
  value: T
  label: string
}

export function SegmentedGlassControl<T extends string>({
  options,
  value,
  onChange,
  layoutId = 'segmented-pill',
}: {
  options: SegmentedOption<T>[]
  value: T
  onChange: (v: T) => void
  layoutId?: string
}) {
  return (
    <div className="segmented" role="tablist">
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            className={`segmented-item ${active ? 'segmented-item--active' : ''}`}
            onClick={() => onChange(opt.value)}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                className="segmented-bg"
                transition={{ type: 'spring', stiffness: 420, damping: 34 }}
              />
            )}
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}

/* --------------------------------------------------------------------------
   ThinkingPill — inspired by affectUI Thinking Loader
   Calm 8-ray rotating spinner pill for active inference / training runs.
   -------------------------------------------------------------------------- */
export function ThinkingPill({ label = 'Running EndoNet…' }: { label?: string }) {
  return (
    <span className="thinking-pill" role="status" aria-live="polite">
      <svg className="ray-spinner" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
        {[0, 45, 90, 135, 180, 225, 270, 315].map((deg, idx) => (
          <line
            key={deg}
            x1="12"
            y1="3"
            x2="12"
            y2="6.2"
            transform={`rotate(${deg} 12 12)`}
            opacity={0.22 + (idx / 7) * 0.78}
          />
        ))}
      </svg>
      {label}
    </span>
  )
}

/* --------------------------------------------------------------------------
   PipelineCallCard — inspired by affectUI Tool Call Card
   Compact single-line execution card with live timer, status, expandable log.
   -------------------------------------------------------------------------- */
export function PipelineCallCard({
  title,
  command,
  status,
  durationSec,
  logs,
  onCancel,
  defaultExpanded = false,
}: {
  title: string
  command: string
  status: 'running' | 'completed' | 'failed' | 'canceled'
  durationSec?: number
  logs: string[]
  onCancel?: () => void
  defaultExpanded?: boolean
}) {
  const [open, setOpen] = useState(defaultExpanded)

  const statusBadge = {
    running: { label: 'Running', cls: 'badge badge--warning' },
    completed: { label: 'Done', cls: 'badge badge--success' },
    failed: { label: 'Failed', cls: 'badge badge--danger' },
    canceled: { label: 'Canceled', cls: 'badge' },
  }[status]

  return (
    <div className="tool-call-card">
      <button type="button" className="tool-call-head" onClick={() => setOpen((o) => !o)}>
        <span className="row-gap" style={{ gap: 9, minWidth: 0 }}>
          {status === 'running' && <Loader2 size={15} className="ray-spinner" color="var(--warning)" />}
          {status === 'completed' && <Check size={15} color="var(--success)" />}
          {status === 'failed' && <AlertCircle size={15} color="var(--danger)" />}
          {status === 'canceled' && <X size={15} color="var(--text-muted)" />}
          <span style={{ fontWeight: 600 }}>{title}</span>
          <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 360 }}>
            {command}
          </span>
        </span>
        <span className="row-gap" style={{ gap: 8 }}>
          {typeof durationSec === 'number' && (
            <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <Clock size={12} />
              {durationSec.toFixed(1)}s
            </span>
          )}
          <span className={statusBadge.cls}>{statusBadge.label}</span>
          {status === 'running' && onCancel && (
            <span
              role="button"
              tabIndex={0}
              className="btn btn--sm btn--danger"
              onClick={(e) => {
                e.stopPropagation()
                onCancel()
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.stopPropagation()
                  onCancel()
                }
              }}
            >
              Stop
            </span>
          )}
          {open ? <ChevronDown size={15} color="var(--text-muted)" /> : <ChevronRight size={15} color="var(--text-muted)" />}
        </span>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            style={{ overflow: 'hidden' }}
          >
            <pre className="tool-call-log">{logs.length ? logs.join('\n') : 'Waiting for output…'}</pre>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

/* --------------------------------------------------------------------------
   ProgressTracker — inspired by affectUI Progress Tracker
   -------------------------------------------------------------------------- */
export interface TrackerStep {
  title: string
  detail: string
  state: 'done' | 'active' | 'pending'
}

export function ProgressTracker({ steps }: { steps: TrackerStep[] }) {
  const doneCount = steps.filter((s) => s.state === 'done').length
  const pct = steps.length ? (doneCount / steps.length) * 100 : 0

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 10 }}>
        <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', fontWeight: 550 }}>
          Pipeline readiness
        </span>
        <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
          {doneCount}/{steps.length} complete
        </span>
      </div>
      <div className="meter-track" style={{ marginBottom: 12 }}>
        <motion.div
          className="meter-fill"
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
          style={{ background: 'linear-gradient(90deg, var(--accent), var(--accent-teal))' }}
        />
      </div>
      <div>
        {steps.map((step, i) => (
          <div key={step.title} className="tracker-item">
            <span
              className={`tracker-node ${
                step.state === 'done' ? 'tracker-node--done' : step.state === 'active' ? 'tracker-node--active' : ''
              }`}
            >
              {step.state === 'done' ? <Check size={13} /> : i + 1}
            </span>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>{step.title}</div>
              <div style={{ fontSize: '0.77rem', color: 'var(--text-secondary)' }}>{step.detail}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

/* --------------------------------------------------------------------------
   GlassSwitch — accessible immediate toggle
   -------------------------------------------------------------------------- */
export function GlassSwitch({
  checked,
  onChange,
  label,
  hint,
  id,
}: {
  checked: boolean
  onChange: (next: boolean) => void
  label: string
  hint?: string
  id?: string
}) {
  return (
    <div className="toggle-row">
      <div style={{ minWidth: 0 }}>
        <div style={{ fontWeight: 550 }}>{label}</div>
        {hint && <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>{hint}</div>}
      </div>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        className={`switch ${checked ? 'switch--on' : ''}`}
        onClick={() => onChange(!checked)}
      >
        <span className="switch-thumb" />
      </button>
    </div>
  )
}

/* --------------------------------------------------------------------------
   PhaseTimelineRibbon — Remotion-inspired interactive multi-track phase bar
   -------------------------------------------------------------------------- */
export interface TimelineTrack {
  label: string
  phases: number[]
}

export function PhaseTimelineRibbon({
  tracks,
  playheadIndex,
  onSeek,
  showLegend = true,
}: {
  tracks: TimelineTrack[]
  playheadIndex?: number
  onSeek?: (index: number) => void
  showLegend?: boolean
}) {
  const maxLen = Math.max(1, ...tracks.map((t) => t.phases.length))

  const handleClick = (e: React.MouseEvent<HTMLDivElement>, length: number) => {
    if (!onSeek || length <= 0) return
    const rect = e.currentTarget.getBoundingClientRect()
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    onSeek(Math.min(length - 1, Math.floor(ratio * length)))
  }

  return (
    <div className="stack" style={{ gap: 10 }}>
      {tracks.map((track) => {
        const segs: { phase: number; start: number; count: number }[] = []
        track.phases.forEach((p, idx) => {
          const prev = segs[segs.length - 1]
          if (prev && prev.phase === p) prev.count += 1
          else segs.push({ phase: p, start: idx, count: 1 })
        })
        return (
          <div key={track.label} className="timeline-track">
            <span className="timeline-track-label">{track.label}</span>
            <div
              className="timeline-bar"
              onClick={(e) => handleClick(e, track.phases.length)}
              title={onSeek ? 'Click to seek timeline' : undefined}
            >
              {segs.map((seg) => {
                const info = PHASES[seg.phase] ?? PHASES[0]
                return (
                  <div
                    key={`${seg.start}-${seg.phase}`}
                    className="timeline-seg"
                    style={{
                      width: `${(seg.count / Math.max(1, track.phases.length)) * 100}%`,
                      background: info.color,
                    }}
                    title={`${info.name} (${seg.start}s – ${seg.start + seg.count}s)`}
                  />
                )
              })}
              {typeof playheadIndex === 'number' && (
                <div
                  className="timeline-playhead"
                  style={{ left: `${(playheadIndex / Math.max(1, maxLen - 1)) * 100}%` }}
                />
              )}
            </div>
          </div>
        )
      })}
      {showLegend && (
        <div className="legend-row">
          {PHASES.map((p) => (
            <span key={p.id} className="legend-item">
              <span className="phase-swatch" style={{ background: p.color, marginRight: 0 }} />
              <span>{p.id}: {p.short}</span>
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
