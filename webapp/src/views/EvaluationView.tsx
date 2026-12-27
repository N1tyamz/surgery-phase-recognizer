import { useState } from 'react'
import { motion } from 'motion/react'
import { Play, BarChart3 } from 'lucide-react'
import { PHASES, type EvalMetricsReport, type HealthInfo, type JobInfo } from '../data/constants'
import { PhaseTimelineRibbon, PipelineCallCard, SegmentedGlassControl } from '../components/AffectUI'

interface EvaluationViewProps {
  report: EvalMetricsReport
  health: HealthInfo | null
  backendOnline: boolean
  jobs: JobInfo[]
  onStartEval: (payload: Record<string, unknown>) => Promise<void>
  onCancelJob: (id: string) => Promise<void>
}

type ModelKey = 'raw' | 'hmm' | 'bilstm'

export function EvaluationView({
  report,
  health,
  backendOnline,
  jobs,
  onStartEval,
  onCancelJob,
}: EvaluationViewProps) {
  const [selectedModel, setSelectedModel] = useState<ModelKey>(
    report.endonet_bilstm ? 'bilstm' : report.endonet_hmm ? 'hmm' : 'raw',
  )
  const [cmMode, setCmMode] = useState<'pct' | 'count'>('pct')
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number; count: number; pct: number } | null>(null)

  const options: { value: ModelKey; label: string }[] = [{ value: 'raw', label: 'EndoNet Raw' }]
  if (report.endonet_hmm) options.push({ value: 'hmm', label: '+ HMM Viterbi' })
  if (report.endonet_bilstm) options.push({ value: 'bilstm', label: '+ BiLSTM' })

  const activeBlock =
    selectedModel === 'bilstm' && report.endonet_bilstm
      ? report.endonet_bilstm
      : selectedModel === 'hmm' && report.endonet_hmm
        ? report.endonet_hmm
        : report.endonet_raw

  const activeCM = report.confusion_matrices?.[selectedModel] ?? report.confusion_matrices?.raw
  const evalJobs = jobs.filter((j) => j.type === 'evaluate').slice(0, 2)

  const timelineTracks = report.timeline_sample
    ? [
        { label: 'Ground Truth', phases: report.timeline_sample.gt },
        { label: 'EndoNet Raw', phases: report.timeline_sample.raw },
        ...(report.timeline_sample.hmm ? [{ label: '+ HMM Viterbi', phases: report.timeline_sample.hmm }] : []),
        ...(report.timeline_sample.bilstm ? [{ label: '+ BiLSTM', phases: report.timeline_sample.bilstm }] : []),
      ]
    : []

  return (
    <motion.div
      className="stack"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.34, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="page-header">
        <div>
          <div className="row-gap" style={{ marginBottom: 6 }}>
            <h1 className="page-title">Evaluation Analytics</h1>
            {report.is_demo && <span className="badge badge--accent">Representative Demo Metrics</span>}
          </div>
          <p className="page-subtitle">
            Test split benchmark across {report.num_videos} videos ({report.num_frames.toLocaleString()} frames at 1 fps). Compare Raw EndoNet vs. HMM Viterbi vs. BiLSTM smoothing.
          </p>
        </div>
        <div className="row-gap">
          <SegmentedGlassControl layoutId="eval-model" value={selectedModel} onChange={setSelectedModel} options={options} />
          <button
            type="button"
            className="btn btn--primary"
            disabled={!backendOnline || !health?.torch_available || !health?.checkpoints.includes('best_endonet.pt')}
            onClick={() =>
              void onStartEval({
                checkpoint: 'checkpoints/best_endonet.pt',
                hmm_path: health?.checkpoints.includes('phase_hmm.npz') ? 'checkpoints/phase_hmm.npz' : null,
                temporal_checkpoint: health?.checkpoints.includes('best_bilstm.pt') ? 'checkpoints/best_bilstm.pt' : null,
              })
            }
          >
            <Play size={14} />
            Run Test Eval
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid-4">
        <div className="glass-panel glass-panel--tight">
          <div className="kpi-label">Phase Accuracy</div>
          <div className="kpi-value" style={{ color: 'var(--success)' }}>
            {(activeBlock.summary.accuracy * 100).toFixed(2)}%
          </div>
          <div className="kpi-meta">Overall frame-level match</div>
        </div>
        <div className="glass-panel glass-panel--tight">
          <div className="kpi-label">Macro F1</div>
          <div className="kpi-value" style={{ color: 'var(--accent)' }}>
            {(activeBlock.summary.macro_f1 * 100).toFixed(2)}%
          </div>
          <div className="kpi-meta">
            P {(activeBlock.summary.macro_precision * 100).toFixed(1)}% · R {(activeBlock.summary.macro_recall * 100).toFixed(1)}%
          </div>
        </div>
        <div className="glass-panel glass-panel--tight">
          <div className="kpi-label">Macro Jaccard (IoU)</div>
          <div className="kpi-value" style={{ color: 'var(--accent-teal)' }}>
            {(activeBlock.summary.macro_jaccard * 100).toFixed(2)}%
          </div>
          <div className="kpi-meta">Mean per-phase intersection/union</div>
        </div>
        <div className="glass-panel glass-panel--tight">
          <div className="kpi-label">Tool Presence mAP</div>
          <div className="kpi-value" style={{ color: 'var(--warning)' }}>
            {(report.tool_detection.mAP * 100).toFixed(2)}%
          </div>
          <div className="kpi-meta">Mean Average Precision (7 tools)</div>
        </div>
      </div>

      {evalJobs.map((job) => (
        <PipelineCallCard
          key={job.id}
          title="evaluate.py"
          command={job.command.slice(2).join(' ')}
          status={job.status}
          durationSec={(job.finished_at ?? Date.now() / 1000) - job.started_at}
          logs={job.logs}
          onCancel={() => onCancelJob(job.id)}
          defaultExpanded={job.status === 'running'}
        />
      ))}

      {/* Confusion Matrix + Tool AP */}
      <div className="split-aside">
        <div className="glass-panel stack" style={{ gap: 14 }}>
          <div className="row-between">
            <div>
              <h2 className="section-title">7×7 Phase Confusion Matrix</h2>
              <p className="section-desc">
                {hoverCell
                  ? `True ${PHASES[hoverCell.r].name} → Pred ${PHASES[hoverCell.c].name}: ${hoverCell.count.toLocaleString()} frames (${hoverCell.pct.toFixed(1)}%)`
                  : 'Hover any cell to inspect true-vs-predicted frame distribution.'}
              </p>
            </div>
            <SegmentedGlassControl
              layoutId="cm-mode"
              value={cmMode}
              onChange={setCmMode}
              options={[
                { value: 'pct', label: 'Row %' },
                { value: 'count', label: 'Counts' },
              ]}
            />
          </div>

          {activeCM ? (
            <div style={{ overflowX: 'auto' }}>
              <div className="cm-grid">
                <span />
                {PHASES.map((p) => (
                  <span key={`col-${p.id}`} className="cm-label cm-label--col">
                    {p.short}
                  </span>
                ))}
                {activeCM.map((row, r) => {
                  const rowSum = Math.max(1, row.reduce((a, b) => a + b, 0))
                  return (
                    <div key={`row-${r}`} style={{ display: 'contents' }}>
                      <span className="cm-label" title={PHASES[r].name}>{PHASES[r].short}</span>
                      {row.map((val, c) => {
                        const pct = (val / rowSum) * 100
                        const intensity = Math.max(0.06, Math.min(0.92, val / rowSum))
                        const isDiag = r === c
                        const bg = isDiag
                          ? `rgba(56, 189, 248, ${intensity})`
                          : `rgba(230, 100, 101, ${intensity * 0.85})`
                        return (
                          <div
                            key={`${r}-${c}`}
                            className="cm-cell"
                            style={{
                              background: bg,
                              color: intensity > 0.42 ? '#05131f' : 'var(--text-primary)',
                            }}
                            onMouseEnter={() => setHoverCell({ r, c, count: val, pct })}
                            onMouseLeave={() => setHoverCell(null)}
                          >
                            {cmMode === 'pct' ? `${pct.toFixed(0)}%` : val > 999 ? `${(val / 1000).toFixed(1)}k` : val}
                          </div>
                        )
                      })}
                    </div>
                  )
                })}
              </div>
            </div>
          ) : (
            <div className="glass-subtle" style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
              Run <span className="mono">evaluate.py</span> to populate confusion matrix data, or view <span className="mono">outputs/confusion_matrix.png</span>.
            </div>
          )}
        </div>

        <div className="glass-panel stack" style={{ gap: 14 }}>
          <div className="row-gap">
            <BarChart3 size={17} color="var(--accent)" />
            <div>
              <h2 className="section-title">Per-Tool Average Precision</h2>
              <p className="section-desc">Binary presence detection across test frames.</p>
            </div>
          </div>
          <div className="stack" style={{ gap: 12 }}>
            {Object.entries(report.tool_detection.per_tool_ap).map(([tool, ap]) => (
              <div key={tool} className="meter-row">
                <div className="row-between" style={{ fontSize: '0.8rem' }}>
                  <span style={{ fontWeight: 550 }}>{tool}</span>
                  <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                    {typeof ap === 'number' ? `${(ap * 100).toFixed(1)}%` : 'N/A'}
                  </span>
                </div>
                <div className="meter-track">
                  <motion.div
                    className="meter-fill"
                    initial={{ width: 0 }}
                    animate={{ width: `${typeof ap === 'number' ? ap * 100 : 0}%` }}
                    transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
                    style={{ background: 'linear-gradient(90deg, var(--accent), var(--accent-teal))' }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Phase Timeline Ribbon */}
      {timelineTracks.length > 0 && (
        <div className="glass-panel stack" style={{ gap: 14 }}>
          <div>
            <h2 className="section-title">
              Phase Timeline Ribbon — video{String(report.timeline_sample?.video_id ?? 41).padStart(2, '0')}
            </h2>
            <p className="section-desc">
              Compare raw CNN frame-level flicker against HMM Viterbi and BiLSTM temporal smoothing.
            </p>
          </div>
          <PhaseTimelineRibbon tracks={timelineTracks} />
        </div>
      )}

      {/* Per-Phase Breakdown Table */}
      <div className="glass-panel">
        <h2 className="section-title" style={{ marginBottom: 12 }}>Per-Phase Breakdown</h2>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Phase</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1 Score</th>
                <th>Jaccard (IoU)</th>
                <th>Support (Frames)</th>
              </tr>
            </thead>
            <tbody>
              {activeBlock.per_phase.map((row, idx) => (
                <tr key={row.phase}>
                  <td>
                    <span className="phase-swatch" style={{ background: PHASES[idx]?.color ?? 'var(--accent)' }} />
                    <span style={{ fontWeight: 550 }}>{row.phase}</span>
                  </td>
                  <td className="mono">{(row.precision * 100).toFixed(2)}%</td>
                  <td className="mono">{(row.recall * 100).toFixed(2)}%</td>
                  <td className="mono" style={{ fontWeight: 600 }}>{(row.f1 * 100).toFixed(2)}%</td>
                  <td className="mono">{(row.jaccard * 100).toFixed(2)}%</td>
                  <td className="mono" style={{ color: 'var(--text-secondary)' }}>{row.support.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </motion.div>
  )
}
