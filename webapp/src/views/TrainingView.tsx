import { useState } from 'react'
import { motion } from 'motion/react'
import { Play, Layers, Sparkles } from 'lucide-react'
import type { HealthInfo, JobInfo, ProjectConfig, TrainEpochRow } from '../data/constants'
import { GlassSwitch, PipelineCallCard, SegmentedGlassControl, ThinkingPill } from '../components/AffectUI'

interface TrainingViewProps {
  config: ProjectConfig
  health: HealthInfo | null
  backendOnline: boolean
  history: TrainEpochRow[]
  historyIsDemo: boolean
  jobs: JobInfo[]
  onStartTrain: (payload: Record<string, unknown>) => Promise<void>
  onStartTemporal: (payload: Record<string, unknown>) => Promise<void>
  onCancelJob: (id: string) => Promise<void>
}

function LineChart({
  rows,
  series,
  yDomain,
  title,
}: {
  rows: TrainEpochRow[]
  series: { key: keyof TrainEpochRow; label: string; color: string; dashed?: boolean }[]
  yDomain?: [number, number]
  title: string
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const width = 540
  const height = 220
  const pad = { top: 18, right: 16, bottom: 28, left: 40 }
  const innerW = width - pad.left - pad.right
  const innerH = height - pad.top - pad.bottom

  const allVals: number[] = []
  for (const s of series) {
    for (const r of rows) {
      const v = r[s.key]
      if (typeof v === 'number') allVals.push(v)
    }
  }
  const minY = yDomain ? yDomain[0] : Math.min(0, ...allVals)
  const maxY = yDomain ? yDomain[1] : Math.max(1, ...allVals) * 1.05
  const xAt = (i: number) => pad.left + (i / Math.max(1, rows.length - 1)) * innerW
  const yAt = (v: number) => pad.top + innerH - ((v - minY) / Math.max(1e-6, maxY - minY)) * innerH

  return (
    <div className="glass-subtle" style={{ padding: 14 }}>
      <div className="row-between" style={{ marginBottom: 8 }}>
        <span style={{ fontSize: '0.84rem', fontWeight: 650 }}>{title}</span>
        <div className="row-gap" style={{ gap: 12 }}>
          {series.map((s) => (
            <span key={s.key} style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span style={{ width: 10, height: 2.5, background: s.color, display: 'inline-block', borderRadius: 2 }} />
              {s.label}
            </span>
          ))}
        </div>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: 'auto', display: 'block' }}
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          if (!rows.length) return
          const rect = e.currentTarget.getBoundingClientRect()
          const relX = ((e.clientX - rect.left) / rect.width) * width - pad.left
          const idx = Math.round((relX / innerW) * (rows.length - 1))
          setHoverIdx(Math.max(0, Math.min(rows.length - 1, idx)))
        }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const val = minY + (maxY - minY) * t
          const y = yAt(val)
          return (
            <g key={t}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="var(--divider)" strokeWidth={1} />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize={10} fill="var(--text-muted)" fontFamily="var(--font-mono)">
                {val.toFixed(1)}
              </text>
            </g>
          )
        })}

        {series.map((s) => {
          const pts = rows
            .map((r, i) => (typeof r[s.key] === 'number' ? `${xAt(i)},${yAt(r[s.key] as number)}` : null))
            .filter(Boolean)
            .join(' ')
          if (!pts) return null
          return (
            <polyline
              key={s.key}
              fill="none"
              stroke={s.color}
              strokeWidth={2.2}
              strokeDasharray={s.dashed ? '5 4' : undefined}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={pts}
            />
          )
        })}

        {hoverIdx !== null && rows[hoverIdx] && (
          <line
            x1={xAt(hoverIdx)}
            x2={xAt(hoverIdx)}
            y1={pad.top}
            y2={height - pad.bottom}
            stroke="var(--glass-border-strong)"
            strokeDasharray="3 3"
          />
        )}

        <text x={pad.left} y={height - 6} fontSize={10} fill="var(--text-muted)" fontFamily="var(--font-mono)">
          Ep {rows[0]?.epoch ?? 1}
        </text>
        <text x={width - pad.right} y={height - 6} textAnchor="end" fontSize={10} fill="var(--text-muted)" fontFamily="var(--font-mono)">
          Ep {rows[rows.length - 1]?.epoch ?? 20}
        </text>
      </svg>
      {hoverIdx !== null && rows[hoverIdx] && (
        <div className="row-gap mono" style={{ marginTop: 6, fontSize: '0.73rem', color: 'var(--text-secondary)', gap: 14 }}>
          <strong style={{ color: 'var(--text-primary)' }}>Epoch {rows[hoverIdx].epoch}</strong>
          {series.map((s) => {
            const v = rows[hoverIdx][s.key]
            return typeof v === 'number' ? (
              <span key={s.key} style={{ color: s.color }}>
                {s.label}: {v.toFixed(4)}
              </span>
            ) : null
          })}
        </div>
      )}
    </div>
  )
}

export function TrainingView({
  config,
  health,
  backendOnline,
  history,
  historyIsDemo,
  jobs,
  onStartTrain,
  onStartTemporal,
  onCancelJob,
}: TrainingViewProps) {
  const [stage, setStage] = useState<'stage1' | 'stage2'>('stage1')
  const [backbone, setBackbone] = useState<'alexnet' | 'resnet50'>(config.model.backbone)
  const [epochs, setEpochs] = useState(config.training.epochs)
  const [batchSize, setBatchSize] = useState(config.training.batch_size)
  const [lr, setLr] = useState(config.training.learning_rate)
  const [valRatio, setValRatio] = useState(config.dataset.val_split_ratio)
  const [fitHmm, setFitHmm] = useState(true)
  const [tempEpochs, setTempEpochs] = useState(config.temporal.epochs)
  const [tempBatch, setTempBatch] = useState(config.temporal.batch_size)
  const [recompute, setRecompute] = useState(false)

  const relevantJobs = jobs.filter((j) => j.type === 'train' || j.type === 'train_temporal')
  const runningJob = relevantJobs.find((j) => j.status === 'running')

  const launchStage1 = () =>
    onStartTrain({
      backbone,
      epochs,
      batch_size: batchSize,
      lr,
      val_split_ratio: valRatio,
      fit_hmm: fitHmm,
    })

  const launchStage2 = () =>
    onStartTemporal({
      checkpoint: 'checkpoints/best_endonet.pt',
      epochs: tempEpochs,
      batch_size: tempBatch,
      recompute_features: recompute,
      fit_hmm: fitHmm,
    })

  const cliPreview =
    stage === 'stage1'
      ? `python src/train.py --config configs/config.yaml --backbone ${backbone} --epochs ${epochs} --batch_size ${batchSize} --lr ${lr} --val_split_ratio ${valRatio}${fitHmm ? ' --fit_hmm' : ''}`
      : `python src/train_temporal.py --config configs/config.yaml --checkpoint checkpoints/best_endonet.pt --epochs ${tempEpochs} --batch_size ${tempBatch}${recompute ? ' --recompute_features' : ''}${fitHmm ? ' --fit_hmm' : ''}`

  return (
    <motion.div
      className="stack"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.34, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Training Lab</h1>
          <p className="page-subtitle">
            Launch Stage 1 multi-task EndoNet training and Stage 2 BiLSTM/HMM temporal smoothing with live logs and convergence curves.
          </p>
        </div>
        <div className="row-gap">
          {runningJob && <ThinkingPill label={`Running ${runningJob.type}…`} />}
          <SegmentedGlassControl
            layoutId="train-stage"
            value={stage}
            onChange={setStage}
            options={[
              { value: 'stage1', label: 'Stage 1 · EndoNet' },
              { value: 'stage2', label: 'Stage 2 · BiLSTM' },
            ]}
          />
        </div>
      </div>

      {/* Launcher Card */}
      <div className="glass-panel stack" style={{ gap: 16 }}>
        {stage === 'stage1' ? (
          <>
            <div className="row-between">
              <div className="row-gap">
                <Layers size={18} color="var(--accent)" />
                <h2 className="section-title">Stage 1 · Joint Multi-Task CNN</h2>
              </div>
              <span className="badge">λ_phase={config.training.lambda_phase} · λ_tool={config.training.lambda_tool}</span>
            </div>
            <div className="grid-4">
              <div className="field">
                <label htmlFor="tr-backbone">Backbone</label>
                <select id="tr-backbone" className="select" value={backbone} onChange={(e) => setBackbone(e.target.value as 'alexnet' | 'resnet50')}>
                  <option value="resnet50">ResNet50 (2048-dim)</option>
                  <option value="alexnet">AlexNet (4096-dim)</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="tr-epochs">Epochs</label>
                <input id="tr-epochs" className="input mono" type="number" min={1} max={200} value={epochs} onChange={(e) => setEpochs(Number(e.target.value) || 1)} />
              </div>
              <div className="field">
                <label htmlFor="tr-bs">Batch Size</label>
                <input id="tr-bs" className="input mono" type="number" min={1} max={256} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value) || 1)} />
              </div>
              <div className="field">
                <label htmlFor="tr-lr">Learning Rate</label>
                <input id="tr-lr" className="input mono" type="number" step={0.00005} value={lr} onChange={(e) => setLr(Number(e.target.value) || 0.0001)} />
              </div>
            </div>
            <div className="grid-2">
              <div className="field">
                <label htmlFor="tr-val">Video-level Val Split Ratio (0.0 trains all 1–40)</label>
                <input id="tr-val" className="input mono" type="number" step={0.05} min={0} max={0.5} value={valRatio} onChange={(e) => setValRatio(Number(e.target.value))} />
              </div>
              <GlassSwitch
                id="tr-hmm"
                checked={fitHmm}
                onChange={setFitHmm}
                label="Fit PhaseHMM after training"
                hint="Saves checkpoints/phase_hmm.npz from train annotations"
              />
            </div>
          </>
        ) : (
          <>
            <div className="row-between">
              <div className="row-gap">
                <Sparkles size={18} color="var(--accent-teal)" />
                <h2 className="section-title">Stage 2 · BiLSTM Temporal Smoothing</h2>
              </div>
              <span className="badge">Caches per-video features → trains sequence head</span>
            </div>
            <div className="grid-3">
              <div className="field">
                <label htmlFor="t2-epochs">Sequence Epochs</label>
                <input id="t2-epochs" className="input mono" type="number" min={1} max={200} value={tempEpochs} onChange={(e) => setTempEpochs(Number(e.target.value) || 1)} />
              </div>
              <div className="field">
                <label htmlFor="t2-bs">Videos per Batch</label>
                <input id="t2-bs" className="input mono" type="number" min={1} max={32} value={tempBatch} onChange={(e) => setTempBatch(Number(e.target.value) || 1)} />
              </div>
              <GlassSwitch
                id="t2-recompute"
                checked={recompute}
                onChange={setRecompute}
                label="Recompute feature cache"
                hint="Force re-extraction of outputs/features/videoXX.pt"
              />
            </div>
          </>
        )}

        <pre className="code-block">{cliPreview}</pre>

        <div className="row-between">
          <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {backendOnline && (health?.frames_count ?? 0) > 0 && health?.torch_available
              ? `Ready to run on ${health.device.toUpperCase()} (${health.frames_count.toLocaleString()} extracted frames)`
              : 'Live launching requires FastAPI backend, PyTorch, and extracted Cholec80 frames. Copy the command above for Google Colab.'}
          </span>
          <button
            type="button"
            className="btn btn--primary"
            disabled={
              !backendOnline ||
              !health?.torch_available ||
              (stage === 'stage1' ? (health?.frames_count ?? 0) === 0 : !health?.checkpoints.includes('best_endonet.pt')) ||
              Boolean(runningJob)
            }
            onClick={() => void (stage === 'stage1' ? launchStage1() : launchStage2())}
          >
            <Play size={14} />
            {stage === 'stage1' ? 'Start Stage 1 Run' : 'Start Stage 2 Run'}
          </button>
        </div>
      </div>

      {/* Charts */}
      <div className="glass-panel stack" style={{ gap: 14 }}>
        <div className="row-between">
          <div>
            <h2 className="section-title">Convergence Curves</h2>
            <p className="section-desc">Hover over either chart to inspect exact per-epoch training and validation metrics.</p>
          </div>
          {historyIsDemo && <span className="badge badge--accent">Representative Demo Curve</span>}
        </div>
        <div className="grid-2">
          <LineChart
            title="Joint Multi-Task Loss"
            rows={history}
            series={[
              { key: 'train_loss', label: 'Train', color: '#38bdf8' },
              { key: 'val_loss', label: 'Val', color: '#fbbf24', dashed: true },
            ]}
          />
          <LineChart
            title="Phase & Tool Metrics"
            rows={history}
            yDomain={[0, 1]}
            series={[
              { key: 'val_acc', label: 'Val Acc', color: '#34d399' },
              { key: 'val_f1', label: 'Macro F1', color: '#38bdf8' },
              { key: 'val_tool_map', label: 'Tool mAP', color: '#f29b44' },
            ]}
          />
        </div>
      </div>

      {/* Live Job Cards (AffectUI) */}
      {relevantJobs.length > 0 && (
        <div className="glass-panel stack" style={{ gap: 12 }}>
          <h2 className="section-title">Recent Runs</h2>
          {relevantJobs.map((job) => (
            <PipelineCallCard
              key={job.id}
              title={job.type === 'train' ? 'train.py' : 'train_temporal.py'}
              command={job.command.slice(2).join(' ')}
              status={job.status}
              durationSec={(job.finished_at ?? Date.now() / 1000) - job.started_at}
              logs={job.logs}
              onCancel={() => onCancelJob(job.id)}
              defaultExpanded={job.status === 'running'}
            />
          ))}
        </div>
      )}
    </motion.div>
  )
}
