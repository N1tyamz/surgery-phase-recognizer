import { useCallback, useEffect, useState } from 'react'
import { MotionConfig, motion, AnimatePresence } from 'motion/react'
import {
  Activity,
  BarChart3,
  Cpu,
  Film,
  LayoutGrid,
  Moon,
  Sun,
} from 'lucide-react'
import {
  DEFAULT_CONFIG,
  type EvalMetricsReport,
  type HealthInfo,
  type JobInfo,
  type ProjectConfig,
  type TabId,
  type TrainEpochRow,
} from './data/constants'
import { SAMPLE_EVAL_REPORT, SAMPLE_TRAIN_HISTORY } from './data/sampleData'
import {
  cancelJob,
  getArtifacts,
  getConfig,
  getHealth,
  listJobs,
  saveConfig,
  startJob,
} from './services/api'
import { LottieOrb } from './components/LottieOrb'
import surgicalPulse from './animations/surgicalPulse.json'
import { OverviewView } from './views/OverviewView'
import { ArchitectureView } from './views/ArchitectureView'
import { TrainingView } from './views/TrainingView'
import { EvaluationView } from './views/EvaluationView'
import { InferenceView } from './views/InferenceView'

const NAV_ITEMS: { id: TabId; label: string; icon: typeof LayoutGrid }[] = [
  { id: 'overview', label: 'Studio', icon: LayoutGrid },
  { id: 'architecture', label: 'Architecture', icon: Cpu },
  { id: 'training', label: 'Training', icon: Activity },
  { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
  { id: 'inference', label: 'Inference', icon: Film },
]

export default function App() {
  const [tab, setTab] = useState<TabId>('overview')
  const [theme, setTheme] = useState<'dark' | 'light'>('dark')
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [backendOnline, setBackendOnline] = useState(false)
  const [config, setConfig] = useState<ProjectConfig>(DEFAULT_CONFIG)
  const [jobs, setJobs] = useState<JobInfo[]>([])
  const [history, setHistory] = useState<TrainEpochRow[]>(SAMPLE_TRAIN_HISTORY)
  const [historyIsDemo, setHistoryIsDemo] = useState(true)
  const [evalReport, setEvalReport] = useState<EvalMetricsReport>(SAMPLE_EVAL_REPORT)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  const refreshBackend = useCallback(async () => {
    try {
      const h = await getHealth()
      setHealth(h)
      setBackendOnline(true)
      const [cfg, arts, jobList] = await Promise.all([
        getConfig().catch(() => null),
        getArtifacts().catch(() => null),
        listJobs().catch(() => null),
      ])
      if (cfg) setConfig(cfg)
      if (arts?.train_history && arts.train_history.length > 0) {
        setHistory(arts.train_history)
        setHistoryIsDemo(false)
      }
      if (arts?.eval_metrics) {
        setEvalReport({
          ...arts.eval_metrics,
          is_demo: false,
        })
      }
      if (jobList) setJobs(jobList)
    } catch {
      setBackendOnline(false)
    }
  }, [])

  useEffect(() => {
    void refreshBackend()
  }, [refreshBackend])

  // Poll jobs lightly only when backend is online and a job is active
  const hasRunning = jobs.some((j) => j.status === 'running')
  useEffect(() => {
    if (!backendOnline || !hasRunning) return
    const timer = window.setInterval(() => {
      void listJobs()
        .then((list) => {
          setJobs(list)
          if (!list.some((j) => j.status === 'running')) {
            void refreshBackend()
          }
        })
        .catch(() => {})
    }, 1500)
    return () => window.clearInterval(timer)
  }, [backendOnline, hasRunning, refreshBackend])

  const handleSaveConfig = async (next: ProjectConfig) => {
    setConfig(next)
    if (backendOnline) {
      await saveConfig(next).catch(() => {})
    }
  }

  const handleStartJob = async (
    endpoint: 'extract' | 'train' | 'train_temporal' | 'evaluate',
    payload: Record<string, unknown>,
  ) => {
    if (!backendOnline) return
    const job = await startJob(endpoint, payload)
    setJobs((prev) => [job, ...prev])
  }

  const handleCancelJob = async (id: string) => {
    if (!backendOnline) return
    const updated = await cancelJob(id)
    setJobs((prev) => prev.map((j) => (j.id === id ? updated : j)))
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="liquid-backdrop" aria-hidden="true">
        <div className="liquid-orb liquid-orb--one" />
        <div className="liquid-orb liquid-orb--two" />
        <div className="liquid-orb liquid-orb--three" />
      </div>

      <div className="app-shell">
        <header className="topbar-wrap">
          <div className="topbar">
            <div className="brand">
              <div className="brand-orb">
                <LottieOrb animationData={surgicalPulse} size={28} />
              </div>
              <div>
                <div className="brand-title">EndoNet Studio</div>
                <div className="brand-sub">Surgery Phase Recognizer</div>
              </div>
            </div>

            <nav className="nav-rail" aria-label="Primary sections">
              {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
                const active = tab === id
                return (
                  <button
                    key={id}
                    id={`nav-${id}`}
                    type="button"
                    className={`nav-tab ${active ? 'nav-tab--active' : ''}`}
                    onClick={() => setTab(id)}
                    aria-current={active ? 'page' : undefined}
                  >
                    {active && (
                      <motion.span
                        layoutId="topbar-active-pill"
                        className="nav-tab-pill"
                        transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                      />
                    )}
                    <Icon size={15} />
                    <span>{label}</span>
                  </button>
                )
              })}
            </nav>

            <div className="topbar-actions">
              <span className="status-chip" title={backendOnline ? 'Connected to FastAPI backend' : 'Running with representative demo data'}>
                <span className={`status-dot ${hasRunning ? 'status-dot--busy' : backendOnline ? 'status-dot--live' : 'status-dot--demo'}`} />
                {hasRunning ? 'Running Job' : backendOnline ? 'API Live' : 'Demo Mode'}
              </span>
              <button
                id="theme-toggle"
                type="button"
                className="btn btn--icon"
                onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
                aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              >
                {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
              </button>
            </div>
          </div>
        </header>

        <main className="main-content">
          <AnimatePresence mode="wait">
            {tab === 'overview' && (
              <OverviewView
                key="overview"
                health={health}
                backendOnline={backendOnline}
                jobs={jobs}
                onNavigate={setTab}
                onStartExtract={(p) => handleStartJob('extract', p)}
                onCancelJob={handleCancelJob}
              />
            )}
            {tab === 'architecture' && (
              <ArchitectureView
                key="architecture"
                config={config}
                backendOnline={backendOnline}
                onSaveConfig={handleSaveConfig}
              />
            )}
            {tab === 'training' && (
              <TrainingView
                key="training"
                config={config}
                health={health}
                backendOnline={backendOnline}
                history={history}
                historyIsDemo={historyIsDemo}
                jobs={jobs}
                onStartTrain={(p) => handleStartJob('train', p)}
                onStartTemporal={(p) => handleStartJob('train_temporal', p)}
                onCancelJob={handleCancelJob}
              />
            )}
            {tab === 'evaluation' && (
              <EvaluationView
                key="evaluation"
                report={evalReport}
                health={health}
                backendOnline={backendOnline}
                jobs={jobs}
                onStartEval={(p) => handleStartJob('evaluate', p)}
                onCancelJob={handleCancelJob}
              />
            )}
            {tab === 'inference' && (
              <InferenceView
                key="inference"
                health={health}
                backendOnline={backendOnline}
              />
            )}
          </AnimatePresence>
        </main>

        <footer className="app-footer">
          <span>
            EndoNet Multi-Task Architecture · Twinanda et al., 2016 (arXiv:1602.03012) · Cholec80
          </span>
          <span>
            Liquid Glass UI · Motion · Lottie Web · AffectUI & Remotion-inspired Studio
          </span>
        </footer>
      </div>
    </MotionConfig>
  )
}
