import { useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Upload,
  Download,
  FileSpreadsheet,
  Film,
  Sparkles,
} from 'lucide-react'
import {
  PHASES,
  TOOLS,
  formatTime,
  type HealthInfo,
  type InferenceRow,
} from '../data/constants'
import { generateDemoInferenceRows } from '../data/sampleData'
import { runInferenceUpload } from '../services/api'
import { PhaseTimelineRibbon, SegmentedGlassControl } from '../components/AffectUI'
import { LottieOrb } from '../components/LottieOrb'
import radarScan from '../animations/radarScan.json'
import surgicalPulse from '../animations/surgicalPulse.json'

interface InferenceViewProps {
  health: HealthInfo | null
  backendOnline: boolean
}

type SmoothTrack = 'bilstm' | 'hmm' | 'raw'

export function InferenceView({ health, backendOnline }: InferenceViewProps) {
  const demoRows = useMemo(() => generateDemoInferenceRows(), [])
  const [rows, setRows] = useState<InferenceRow[]>(demoRows)
  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [videoName, setVideoName] = useState<string>('video41_demo.mp4')
  const [isDemo, setIsDemo] = useState(true)
  const [smoothing, setSmoothing] = useState<SmoothTrack>('bilstm')
  const [toolThreshold, setToolThreshold] = useState(0.5)
  const [useHmm, setUseHmm] = useState(true)
  const [useBilstm, setUseBilstm] = useState(true)
  const [exportAnnotated, setExportAnnotated] = useState(true)
  const [busy, setBusy] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [annotatedUrl, setAnnotatedUrl] = useState<string | null>(null)
  const [csvServerUrl, setCsvServerUrl] = useState<string | null>(null)

  // Remotion-inspired playback state
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [secIdx, setSecIdx] = useState(24)
  const [dragActive, setDragActive] = useState(false)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  // Keep playhead synced cleanly whether playing real video or stepping through demo timeline
  useEffect(() => {
    if (!playing) return
    if (videoUrl && videoRef.current) {
      videoRef.current.playbackRate = speed
      void videoRef.current.play().catch(() => setPlaying(false))
      return
    }
    const timer = window.setInterval(() => {
      setSecIdx((prev) => (prev + 1 >= rows.length ? 0 : prev + 1))
    }, Math.max(150, 1000 / speed))
    return () => window.clearInterval(timer)
  }, [playing, speed, videoUrl, rows.length])

  useEffect(() => {
    if (!playing && videoRef.current) {
      videoRef.current.pause()
    }
  }, [playing])

  const seekTo = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(rows.length - 1, nextIdx))
    setSecIdx(clamped)
    if (videoRef.current) {
      videoRef.current.currentTime = clamped
    }
  }

  const phaseNameToId = (name?: string, fallbackId = 0) => {
    if (!name) return fallbackId
    const idx = PHASES.findIndex((p) => p.name === name)
    return idx >= 0 ? idx : fallbackId
  }

  const currentRow = rows[secIdx] ?? rows[0]
  const rawTrack = useMemo(
    () => rows.map((r) => phaseNameToId(r.raw_phase ?? r.phase, r.phase_id)),
    [rows],
  )
  const hmmTrack = useMemo(
    () => (rows.some((r) => r.hmm_phase) ? rows.map((r) => phaseNameToId(r.hmm_phase, r.phase_id)) : null),
    [rows],
  )
  const bilstmTrack = useMemo(
    () => (rows.some((r) => r.bilstm_phase) ? rows.map((r) => phaseNameToId(r.bilstm_phase, r.phase_id)) : null),
    [rows],
  )

  const activePhaseId = (() => {
    if (!currentRow) return 0
    if (smoothing === 'bilstm' && bilstmTrack) return bilstmTrack[secIdx] ?? currentRow.phase_id
    if (smoothing === 'hmm' && hmmTrack) return hmmTrack[secIdx] ?? currentRow.phase_id
    return rawTrack[secIdx] ?? currentRow.phase_id
  })()

  const activePhase = PHASES[activePhaseId] ?? PHASES[0]
  const activeTools = TOOLS.filter((t) => Number(currentRow?.[t] ?? 0) >= toolThreshold)

  const handleFile = async (file: File) => {
    setErrorMsg(null)
    setPlaying(false)
    setAnnotatedUrl(null)
    setCsvServerUrl(null)

    const localUrl = URL.createObjectURL(file)
    setVideoUrl(localUrl)
    setVideoName(file.name)
    setSecIdx(0)

    if (!backendOnline || !health?.torch_available || !health?.checkpoints.includes('best_endonet.pt')) {
      setIsDemo(true)
      setErrorMsg(
        'Loaded your video in local preview mode. To run live PyTorch inference, start webapp/server.py with a trained checkpoints/best_endonet.pt checkpoint.',
      )
      return
    }

    setBusy(true)
    try {
      const fd = new FormData()
      fd.append('video', file)
      fd.append('use_hmm', String(useHmm))
      fd.append('use_bilstm', String(useBilstm))
      fd.append('export_video', String(exportAnnotated))
      fd.append('tool_threshold', String(toolThreshold))
      const res = await runInferenceUpload(fd)
      setRows(res.rows)
      setIsDemo(res.mode === 'demo')
      setCsvServerUrl(res.csv_url ?? null)
      setAnnotatedUrl(res.video_url ?? null)
      setSmoothing(res.rows.some((r) => r.bilstm_phase) ? 'bilstm' : res.rows.some((r) => r.hmm_phase) ? 'hmm' : 'raw')
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Inference failed.')
    } finally {
      setBusy(false)
    }
  }

  const downloadCsv = () => {
    if (csvServerUrl) {
      window.open(csvServerUrl, '_blank')
      return
    }
    const headers = Object.keys(rows[0] ?? {})
    const csvLines = [headers.join(',')]
    for (const r of rows) {
      csvLines.push(headers.map((h) => String(r[h] ?? '')).join(','))
    }
    const blob = new Blob([csvLines.join('\n')], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${videoName.replace(/\.[^.]+$/, '')}_timeline.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadJson = () => {
    const blob = new Blob([JSON.stringify(rows, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${videoName.replace(/\.[^.]+$/, '')}_timeline.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const trackOptions: { value: SmoothTrack; label: string }[] = [{ value: 'raw', label: 'Raw CNN' }]
  if (hmmTrack) trackOptions.push({ value: 'hmm', label: 'HMM' })
  if (bilstmTrack) trackOptions.push({ value: 'bilstm', label: 'BiLSTM' })

  const ribbonTracks = [
    { label: 'EndoNet Raw', phases: rawTrack },
    ...(hmmTrack ? [{ label: '+ HMM Viterbi', phases: hmmTrack }] : []),
    ...(bilstmTrack ? [{ label: '+ BiLSTM', phases: bilstmTrack }] : []),
  ]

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
            <h1 className="page-title">Video Inference Studio</h1>
            <span className={`badge ${isDemo ? 'badge--accent' : 'badge--success'}`}>
              {isDemo ? 'Interactive Demo Timeline' : 'Live EndoNet Output'}
            </span>
          </div>
          <p className="page-subtitle">
            Frame-accurate 1 fps playback with synced surgical phase lower-third HUD, tool probability telemetry, temporal smoothing toggles, and CSV/MP4 export.
          </p>
        </div>
        <div className="row-gap">
          <button type="button" className="btn" onClick={downloadJson}>
            <Download size={14} />
            JSON
          </button>
          <button type="button" className="btn btn--primary" onClick={downloadCsv}>
            <FileSpreadsheet size={14} />
            Export CSV Timeline
          </button>
        </div>
      </div>

      <div className="split-aside">
        {/* Main Video Stage (Remotion-inspired frame-accurate viewport) */}
        <div className="stack" style={{ gap: 14 }}>
          <div className="video-stage">
            {videoUrl ? (
              <video
                ref={videoRef}
                src={videoUrl}
                muted
                playsInline
                onTimeUpdate={(e) => {
                  const sec = Math.floor(e.currentTarget.currentTime)
                  if (sec !== secIdx && sec < rows.length) setSecIdx(sec)
                }}
                onEnded={() => setPlaying(false)}
              />
            ) : (
              <img
                src="/demo-laparoscopy.jpg"
                alt="Simulated laparoscopic surgical training frame"
                style={{
                  transform: `scale(${1 + Math.sin(secIdx * 0.08) * 0.025})`,
                  transition: 'transform 0.55s ease',
                }}
              />
            )}

            {/* Top HUD */}
            <div className="stage-top-hud">
              <span className="stage-hud-pill">
                <LottieOrb animationData={surgicalPulse} size={18} />
                <span className="mono">{formatTime(currentRow?.second ?? secIdx)}</span>
                <span style={{ opacity: 0.5 }}>·</span>
                <span className="mono">Frame {currentRow?.frame_idx ?? secIdx * 25}</span>
              </span>
              <span className="stage-hud-pill">
                <Film size={13} />
                <span>{videoName}</span>
              </span>
            </div>

            {/* Busy Lottie Scan Overlay */}
            {busy && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  background: 'rgba(5, 9, 14, 0.72)',
                  backdropFilter: 'blur(14px)',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 12,
                  color: '#f8fafc',
                }}
              >
                <LottieOrb animationData={radarScan} size={68} ariaLabel="Running video inference" />
                <div style={{ fontWeight: 650, fontSize: '0.96rem' }}>Sampling frames at 1 fps & running EndoNet…</div>
                <div style={{ fontSize: '0.8rem', opacity: 0.72 }}>Computing tool presence, phase logits, and temporal smoothing</div>
              </div>
            )}

            {/* Frosted Liquid Glass Lower-Third Phase Banner */}
            <div className="stage-lower-third">
              <div className="row-between">
                <div className="row-gap" style={{ gap: 10 }}>
                  <span
                    style={{
                      width: 10,
                      height: 30,
                      borderRadius: 5,
                      background: activePhase.color,
                      display: 'inline-block',
                      boxShadow: `0 0 14px ${activePhase.color}99`,
                    }}
                  />
                  <div>
                    <div style={{ fontSize: '0.68rem', letterSpacing: '0.07em', textTransform: 'uppercase', opacity: 0.72 }}>
                      Phase 0{activePhase.id} · {smoothing.toUpperCase()}
                    </div>
                    <div style={{ fontSize: '1.05rem', fontWeight: 700, letterSpacing: '-0.02em' }}>
                      {activePhase.name}
                    </div>
                  </div>
                </div>

                <div style={{ textAlign: 'right' }}>
                  <div className="mono" style={{ fontSize: '1.05rem', fontWeight: 650 }}>
                    {((currentRow?.phase_confidence ?? 0.9) * 100).toFixed(1)}%
                  </div>
                  <div style={{ fontSize: '0.68rem', opacity: 0.68 }}>Confidence</div>
                </div>
              </div>

              <div className="conf-bar-track">
                <div
                  className="conf-bar-fill"
                  style={{
                    width: `${Math.max(5, Math.min(100, (currentRow?.phase_confidence ?? 0.9) * 100))}%`,
                    background: activePhase.color,
                  }}
                />
              </div>

              <div className="row-gap" style={{ gap: 7 }}>
                <span style={{ fontSize: '0.7rem', opacity: 0.65, marginRight: 2 }}>Active tools:</span>
                {activeTools.length > 0 ? (
                  activeTools.map((tool) => (
                    <span
                      key={tool}
                      style={{
                        padding: '3px 9px',
                        borderRadius: 999,
                        fontSize: '0.72rem',
                        fontWeight: 550,
                        background: 'rgba(255,255,255,0.12)',
                        border: `1px solid ${activePhase.color}99`,
                        color: '#f8fafc',
                      }}
                    >
                      {tool} · {Math.round(Number(currentRow?.[tool] ?? 0) * 100)}%
                    </span>
                  ))
                ) : (
                  <span style={{ fontSize: '0.72rem', opacity: 0.6 }}>None above {(toolThreshold * 100).toFixed(0)}%</span>
                )}
              </div>
            </div>
          </div>

          {/* Transport Bar */}
          <div className="glass-panel glass-panel--tight stack" style={{ gap: 12 }}>
            <div className="row-between">
              <div className="row-gap" style={{ gap: 8 }}>
                <button type="button" className="btn btn--icon" onClick={() => seekTo(secIdx - 1)} aria-label="Previous second">
                  <SkipBack size={15} />
                </button>
                <button
                  type="button"
                  className="btn btn--primary"
                  style={{ padding: '8px 18px' }}
                  onClick={() => setPlaying((p) => !p)}
                >
                  {playing ? <Pause size={15} /> : <Play size={15} />}
                  {playing ? 'Pause' : 'Play'}
                </button>
                <button type="button" className="btn btn--icon" onClick={() => seekTo(secIdx + 1)} aria-label="Next second">
                  <SkipForward size={15} />
                </button>
                <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginLeft: 4 }}>
                  {formatTime(secIdx)} / {formatTime(Math.max(0, rows.length - 1))}
                </span>
              </div>

              <div className="row-gap" style={{ gap: 10 }}>
                <SegmentedGlassControl
                  layoutId="inf-smooth"
                  value={smoothing}
                  onChange={setSmoothing}
                  options={trackOptions}
                />
                <select
                  aria-label="Playback speed"
                  className="select mono"
                  style={{ width: 82, padding: '6px 9px', fontSize: '0.78rem' }}
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                >
                  <option value={0.5}>0.5×</option>
                  <option value={1}>1×</option>
                  <option value={2}>2×</option>
                  <option value={4}>4×</option>
                </select>
              </div>
            </div>

            <PhaseTimelineRibbon
              tracks={ribbonTracks}
              playheadIndex={secIdx}
              onSeek={seekTo}
            />
          </div>
        </div>

        {/* Right Rail: Upload + Tool Telemetry */}
        <div className="stack" style={{ gap: 16 }}>
          <div className="glass-panel stack" style={{ gap: 12 }}>
            <h2 className="section-title">Analyze Video</h2>
            <div
              className={`dropzone ${dragActive ? 'dropzone--active' : ''}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault()
                setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragActive(false)
                const file = e.dataTransfer.files?.[0]
                if (file) void handleFile(file)
              }}
            >
              <Upload size={20} color="var(--accent)" style={{ marginBottom: 6 }} />
              <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>Drop laparoscopic .mp4 here</div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 2 }}>
                or click to browse (.mp4, .avi, .mov, .mkv)
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="video/*"
                hidden
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) void handleFile(file)
                }}
              />
            </div>

            <div className="row-gap" style={{ fontSize: '0.78rem', justifyContent: 'space-between' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="checkbox" checked={useHmm} onChange={(e) => setUseHmm(e.target.checked)} />
                HMM
              </label>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="checkbox" checked={useBilstm} onChange={(e) => setUseBilstm(e.target.checked)} />
                BiLSTM
              </label>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="checkbox" checked={exportAnnotated} onChange={(e) => setExportAnnotated(e.target.checked)} />
                Annotated MP4
              </label>
            </div>

            {errorMsg && (
              <div className="glass-subtle" style={{ fontSize: '0.76rem', color: 'var(--warning)' }}>
                {errorMsg}
              </div>
            )}

            {annotatedUrl && (
              <a className="btn btn--primary" href={annotatedUrl} target="_blank" rel="noreferrer">
                <Sparkles size={14} />
                Download Annotated MP4
              </a>
            )}
          </div>

          {/* Live Tool Probabilities at Current Second */}
          <div className="glass-panel stack" style={{ gap: 12 }}>
            <div className="row-between">
              <h2 className="section-title">Tool Probabilities</h2>
              <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                t = {secIdx}s
              </span>
            </div>

            <div className="field">
              <label htmlFor="tool-thresh">
                <span>Detection threshold</span>
                <span className="mono">{Math.round(toolThreshold * 100)}%</span>
              </label>
              <input
                id="tool-thresh"
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={toolThreshold}
                onChange={(e) => setToolThreshold(Number(e.target.value))}
                style={{ accentColor: 'var(--accent)' }}
              />
            </div>

            <div className="stack" style={{ gap: 10 }}>
              {TOOLS.map((tool) => {
                const prob = Number(currentRow?.[tool] ?? 0)
                const active = prob >= toolThreshold
                return (
                  <div key={tool} className="meter-row">
                    <div className="row-between" style={{ fontSize: '0.79rem' }}>
                      <span style={{ fontWeight: active ? 650 : 450, color: active ? 'var(--text-primary)' : 'var(--text-secondary)' }}>
                        {tool}
                      </span>
                      <span className="mono" style={{ color: active ? 'var(--accent)' : 'var(--text-muted)' }}>
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="meter-track">
                      <div
                        className="meter-fill"
                        style={{
                          width: `${prob * 100}%`,
                          background: active ? activePhase.color : 'rgba(148,163,184,0.35)',
                        }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Timeline CSV Preview Table */}
      <div className="glass-panel">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <h2 className="section-title">CSV Timeline Preview</h2>
          <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            Showing {Math.min(12, rows.length)} of {rows.length} rows around {formatTime(secIdx)}
          </span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Frame</th>
                <th>Predicted Phase</th>
                <th>Confidence</th>
                <th>Top Active Tools</th>
              </tr>
            </thead>
            <tbody>
              {rows
                .slice(Math.max(0, secIdx - 3), Math.min(rows.length, secIdx + 9))
                .map((r) => {
                  const rowIdx = Math.round(r.second)
                  const isCurrent = rowIdx === secIdx
                  const pid = phaseNameToId(
                    smoothing === 'bilstm' ? r.bilstm_phase ?? r.phase : smoothing === 'hmm' ? r.hmm_phase ?? r.phase : r.raw_phase ?? r.phase,
                    r.phase_id,
                  )
                  const pInfo = PHASES[pid] ?? PHASES[0]
                  const tList = TOOLS.filter((t) => Number(r[t] ?? 0) >= toolThreshold).join(', ') || '—'
                  return (
                    <tr
                      key={`${r.second}-${r.frame_idx}`}
                      onClick={() => seekTo(rowIdx)}
                      style={{
                        cursor: 'pointer',
                        background: isCurrent ? 'var(--accent-soft)' : undefined,
                      }}
                    >
                      <td className="mono">{r.timestamp}</td>
                      <td className="mono" style={{ color: 'var(--text-secondary)' }}>{r.frame_idx}</td>
                      <td>
                        <span className="phase-swatch" style={{ background: pInfo.color }} />
                        <span style={{ fontWeight: isCurrent ? 650 : 450 }}>{pInfo.name}</span>
                      </td>
                      <td className="mono">{(r.phase_confidence * 100).toFixed(1)}%</td>
                      <td style={{ color: 'var(--text-secondary)', fontSize: '0.78rem' }}>{tList}</td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
      </div>
    </motion.div>
  )
}
