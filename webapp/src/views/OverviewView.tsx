import { useState } from 'react'
import { motion } from 'motion/react'
import { ArrowRight, Copy, Check, Film, Play, Layers, Wrench, Split, Cpu } from 'lucide-react'
import { PHASES, TOOLS, type HealthInfo, type JobInfo, type TabId } from '../data/constants'
import { GlassSwitch, PipelineCallCard, ProgressTracker, type TrackerStep } from '../components/AffectUI'
import { LottieOrb } from '../components/LottieOrb'
import surgicalPulse from '../animations/surgicalPulse.json'

interface OverviewViewProps {
  health: HealthInfo | null
  backendOnline: boolean
  jobs: JobInfo[]
  onNavigate: (tab: TabId) => void
  onStartExtract: (payload: Record<string, unknown>) => Promise<void>
  onCancelJob: (id: string) => Promise<void>
}

export function OverviewView({
  health,
  backendOnline,
  jobs,
  onNavigate,
  onStartExtract,
  onCancelJob,
}: OverviewViewProps) {
  const [backend, setBackend] = useState<'opencv' | 'ffmpeg'>('ffmpeg')
  const [fps, setFps] = useState(1)
  const [resizeSide, setResizeSide] = useState(256)
  const [skipExisting, setSkipExisting] = useState(true)
  const [copied, setCopied] = useState(false)
  const [launching, setLaunching] = useState(false)

  const extractCmd = `python src/extract_frames.py --video_dir data/cholec80/videos --out_dir data/cholec80/frames --fps ${fps} --backend ${backend}${resizeSide > 0 ? ` --resize_short_side ${resizeSide}` : ''}${skipExisting ? ' --skip_existing' : ''}`

  const handleCopy = () => {
    navigator.clipboard?.writeText(extractCmd)
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }

  const handleRunExtract = async () => {
    setLaunching(true)
    try {
      await onStartExtract({
        backend,
        fps,
        resize_short_side: resizeSide,
        skip_existing: skipExisting,
      })
    } finally {
      setLaunching(false)
    }
  }

  const steps: TrackerStep[] = [
    {
      title: 'Extract 1 fps frames',
      detail: health?.frames_count
        ? `${health.frames_count.toLocaleString()} frames detected on disk`
        : 'Decode video01–video80 into 1 fps JPEGs (OpenCV or FFmpeg)',
      state: (health?.frames_count ?? 0) > 0 ? 'done' : 'active',
    },
    {
      title: 'Train EndoNet (Stage 1)',
      detail: health?.checkpoints.includes('best_endonet.pt')
        ? 'best_endonet.pt checkpoint ready'
        : 'Multi-task CNN over videos 01–40 with joint phase + tool loss',
      state: health?.checkpoints.includes('best_endonet.pt') ? 'done' : (health?.frames_count ?? 0) > 0 ? 'active' : 'pending',
    },
    {
      title: 'Temporal Smoothing (Stage 2)',
      detail:
        health?.checkpoints.includes('best_bilstm.pt') || health?.checkpoints.includes('phase_hmm.npz')
          ? 'Temporal model artifacts ready'
          : 'Optional BiLSTM sequence model + HMM Viterbi post-processing',
      state:
        health?.checkpoints.includes('best_bilstm.pt') || health?.checkpoints.includes('phase_hmm.npz')
          ? 'done'
          : 'pending',
    },
    {
      title: 'Evaluate Test Split (41–80)',
      detail: health?.has_eval_metrics
        ? 'eval_metrics.json loaded from outputs/'
        : 'Accuracy, Macro F1, Jaccard (IoU), Tool mAP, confusion matrix & ribbon',
      state: health?.has_eval_metrics ? 'done' : 'pending',
    },
    {
      title: 'Single-Video Inference',
      detail: 'Upload any .mp4 to generate CSV timeline, ribbon PNG, and annotated video',
      state: 'pending',
    },
  ]

  const extractJobs = jobs.filter((j) => j.type === 'extract').slice(0, 2)

  return (
    <motion.div
      className="stack"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.36, ease: [0.22, 1, 0.36, 1] }}
    >
      {/* Hero Section */}
      <div className="hero-grid">
        <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', gap: 22 }}>
          <div>
            <div className="row-gap" style={{ marginBottom: 14 }}>
              <span className="badge badge--accent">EndoNet · arXiv:1602.03012</span>
              <span className="badge">Cholec80 · 1 fps</span>
              {!backendOnline && <span className="badge">Interactive Demo Mode</span>}
            </div>
            <h1 className="page-title" style={{ fontSize: 'clamp(1.75rem, 3.1vw, 2.55rem)' }}>
              Surgery Phase Recognizer
            </h1>
            <p className="page-subtitle" style={{ fontSize: '0.96rem', marginTop: 12 }}>
              Multi-task laparoscopic video intelligence uniting pretrained CNN visual representations,
              7-instrument presence prediction, and temporal smoothing via BiLSTM and HMM Viterbi decoding.
            </p>
          </div>

          <div className="row-gap">
            <button type="button" className="btn btn--primary" onClick={() => onNavigate('inference')}>
              <Film size={16} />
              Open Inference Studio
              <ArrowRight size={15} />
            </button>
            <button type="button" className="btn" onClick={() => onNavigate('training')}>
              <Play size={15} />
              Launch Training Lab
            </button>
            <button type="button" className="btn" onClick={() => onNavigate('architecture')}>
              Inspect Architecture
            </button>
          </div>
        </div>

        {/* Visual Frame Showcase (Generated training phantom image) */}
        <div className="hero-frame">
          <img
            src="/demo-laparoscopy.jpg"
            alt="Simulated laparoscopic cholecystectomy training phantom view through an optical scope lens"
          />
          <div className="hero-frame-overlay">
            <div className="row-gap" style={{ gap: 10 }}>
              <LottieOrb animationData={surgicalPulse} size={34} ariaLabel="Active telemetry pulse" />
              <div>
                <div style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.06em', opacity: 0.72 }}>
                  Simulated Preview · Video 41
                </div>
                <div style={{ fontSize: '0.92rem', fontWeight: 650 }}>
                  CalotTriangleDissection · 93.4%
                </div>
              </div>
            </div>
            <span className="badge" style={{ background: 'rgba(56,189,248,0.2)', borderColor: 'rgba(56,189,248,0.45)', color: '#e0f2fe' }}>
              Grasper · Hook
            </span>
          </div>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid-4">
        <div className="glass-panel glass-panel--tight glass-panel--interactive">
          <div className="row-between">
            <span className="kpi-label">Surgical Phases</span>
            <Layers size={16} color="var(--accent)" />
          </div>
          <div className="kpi-value">7</div>
          <div className="kpi-meta">CrossEntropyLoss · 1 fps classification</div>
        </div>
        <div className="glass-panel glass-panel--tight glass-panel--interactive">
          <div className="row-between">
            <span className="kpi-label">Tool Presence</span>
            <Wrench size={16} color="var(--accent-teal)" />
          </div>
          <div className="kpi-value">7</div>
          <div className="kpi-meta">BCEWithLogitsLoss · fused to Phase Head</div>
        </div>
        <div className="glass-panel glass-panel--tight glass-panel--interactive">
          <div className="row-between">
            <span className="kpi-label">Official Split</span>
            <Split size={16} color="var(--success)" />
          </div>
          <div className="kpi-value">40 / 40</div>
          <div className="kpi-meta">Videos 01–40 train · 41–80 test</div>
        </div>
        <div className="glass-panel glass-panel--tight glass-panel--interactive">
          <div className="row-between">
            <span className="kpi-label">Compute Device</span>
            <Cpu size={16} color="var(--warning)" />
          </div>
          <div className="kpi-value" style={{ textTransform: 'uppercase' }}>
            {backendOnline ? (health?.device ?? 'CPU') : 'READY'}
          </div>
          <div className="kpi-meta">
            {backendOnline
              ? `PyTorch ${health?.torch_available ? 'ready' : 'not installed'} · CUDA/MPS/CPU`
              : 'Colab GPU, local CUDA, MPS, or CPU'}
          </div>
        </div>
      </div>

      {/* Split: Pipeline Tracker + Frame Extraction Studio */}
      <div className="split-aside">
        <div className="glass-panel stack" style={{ gap: 16 }}>
          <div className="row-between">
            <div>
              <h2 className="section-title">1 fps Frame Extraction Studio</h2>
              <p className="section-desc">
                Decode Cholec80 <span className="mono">.mp4</span> videos into aligned JPEG frames using OpenCV or FFmpeg.
              </p>
            </div>
            <button type="button" className="btn btn--sm" onClick={handleCopy}>
              {copied ? <Check size={14} color="var(--success)" /> : <Copy size={14} />}
              {copied ? 'Copied' : 'Copy CLI'}
            </button>
          </div>

          <div className="grid-3">
            <div className="field">
              <label htmlFor="ext-backend">Backend</label>
              <select
                id="ext-backend"
                className="select"
                value={backend}
                onChange={(e) => setBackend(e.target.value as 'opencv' | 'ffmpeg')}
              >
                <option value="ffmpeg">FFmpeg (fastest)</option>
                <option value="opencv">OpenCV (zero binaries)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="ext-fps">Target FPS</label>
              <input
                id="ext-fps"
                className="input mono"
                type="number"
                min={1}
                max={25}
                value={fps}
                onChange={(e) => setFps(Math.max(1, Number(e.target.value) || 1))}
              />
            </div>
            <div className="field">
              <label htmlFor="ext-resize">Short-side resize (px)</label>
              <input
                id="ext-resize"
                className="input mono"
                type="number"
                min={0}
                step={32}
                value={resizeSide}
                onChange={(e) => setResizeSide(Math.max(0, Number(e.target.value) || 0))}
              />
            </div>
          </div>

          <GlassSwitch
            id="ext-skip"
            checked={skipExisting}
            onChange={setSkipExisting}
            label="Skip already extracted videos"
            hint="Safe resume if Google Colab disconnects mid-extraction"
          />

          <pre className="code-block">{extractCmd}</pre>

          <div className="row-between">
            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              {backendOnline && health?.dataset_exists
                ? `Found ${health.videos_count} videos in data/cholec80/videos`
                : 'Mount or copy Cholec80 into data/cholec80/ to run live extraction.'}
            </span>
            <button
              type="button"
              className="btn btn--primary"
              disabled={!backendOnline || !health?.dataset_exists || launching}
              onClick={handleRunExtract}
            >
              <Play size={14} />
              {launching ? 'Starting…' : 'Run Extraction'}
            </button>
          </div>

          {extractJobs.map((job) => (
            <PipelineCallCard
              key={job.id}
              title="extract_frames.py"
              command={job.command.slice(2).join(' ')}
              status={job.status}
              durationSec={((job.finished_at ?? Date.now() / 1000) - job.started_at)}
              logs={job.logs}
              onCancel={() => onCancelJob(job.id)}
              defaultExpanded={job.status === 'running'}
            />
          ))}
        </div>

        <div className="glass-panel">
          <h2 className="section-title" style={{ marginBottom: 4 }}>End-to-End Pipeline</h2>
          <p className="section-desc" style={{ marginBottom: 14 }}>
            Live workspace artifact status across all stages.
          </p>
          <ProgressTracker steps={steps} />
        </div>
      </div>

      {/* Cholec80 Taxonomy Reference */}
      <div className="grid-2">
        <div className="glass-panel">
          <h2 className="section-title">7 Surgical Phases</h2>
          <p className="section-desc" style={{ marginBottom: 14 }}>
            Frame-level chronological workflow in laparoscopic cholecystectomy.
          </p>
          <div className="stack" style={{ gap: 9 }}>
            {PHASES.map((p) => (
              <div key={p.id} className="glass-subtle" style={{ padding: '10px 13px', display: 'flex', alignItems: 'flex-start', gap: 11 }}>
                <span className="phase-swatch" style={{ background: p.color, marginTop: 6, marginRight: 0, width: 10, height: 10, flexShrink: 0 }} />
                <div>
                  <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                    <span className="mono" style={{ color: 'var(--text-muted)', marginRight: 6 }}>0{p.id}</span>
                    {p.name}
                  </div>
                  <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: 2 }}>{p.desc}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-panel">
          <h2 className="section-title">7 Binary Tool Labels</h2>
          <p className="section-desc" style={{ marginBottom: 14 }}>
            Multi-label instrument presence fused directly into the Phase Head.
          </p>
          <div className="row-gap" style={{ gap: 10, marginBottom: 18 }}>
            {TOOLS.map((tool, i) => (
              <span
                key={tool}
                className="badge"
                style={{ padding: '8px 13px', fontSize: '0.82rem', color: 'var(--text-primary)' }}
              >
                <span className="mono" style={{ color: 'var(--accent)', fontSize: '0.73rem' }}>T{i}</span>
                {tool}
              </span>
            ))}
          </div>
          <div className="glass-subtle">
            <div style={{ fontSize: '0.78rem', fontWeight: 600, marginBottom: 6 }}>Joint Multi-Task Objective</div>
            <pre className="code-block" style={{ border: 'none', padding: 0, background: 'transparent' }}>
{`L_total = λ_phase · CrossEntropy(phase_logits, y_phase)
        + λ_tool  · BCEWithLogits(tool_logits, y_tool)`}
            </pre>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: 8 }}>
              Official Cholec80 annotations are stored as tab-separated files at 25 fps (phases) and 1 fps (tools). Our{' '}
              <span className="mono">Cholec80Dataset</span> aligns both streams by exact native frame index.
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
