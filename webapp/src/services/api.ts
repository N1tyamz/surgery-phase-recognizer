import type {
  EvalMetricsReport,
  HealthInfo,
  InferenceRow,
  JobInfo,
  ProjectConfig,
  TrainEpochRow,
} from '../data/constants'

const API_BASE = '/api'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText)
    throw new Error(detail || `HTTP ${res.status}`)
  }
  return res.json() as Promise<T>
}

export async function getHealth(): Promise<HealthInfo> {
  return fetchJson<HealthInfo>(`${API_BASE}/health`)
}

export async function getConfig(): Promise<ProjectConfig> {
  return fetchJson<ProjectConfig>(`${API_BASE}/config`)
}

export async function saveConfig(cfg: ProjectConfig): Promise<{ saved: boolean }> {
  return fetchJson<{ saved: boolean }>(`${API_BASE}/config`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cfg),
  })
}

export async function getArtifacts(): Promise<{
  train_history: TrainEpochRow[] | null
  eval_metrics: EvalMetricsReport | null
  plots: string[]
}> {
  return fetchJson(`${API_BASE}/artifacts`)
}

export async function listJobs(): Promise<JobInfo[]> {
  return fetchJson<JobInfo[]>(`${API_BASE}/jobs`)
}

export async function startJob(
  endpoint: 'extract' | 'train' | 'train_temporal' | 'evaluate',
  payload: Record<string, unknown>,
): Promise<JobInfo> {
  return fetchJson<JobInfo>(`${API_BASE}/jobs/${endpoint}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function cancelJob(jobId: string): Promise<JobInfo> {
  return fetchJson<JobInfo>(`${API_BASE}/jobs/${jobId}/cancel`, { method: 'POST' })
}

export interface InferResponse {
  rows: InferenceRow[]
  csv_url?: string
  plot_url?: string
  video_url?: string
  mode: 'live' | 'demo'
  message?: string
}

export async function runInferenceUpload(formData: FormData): Promise<InferResponse> {
  return fetchJson<InferResponse>(`${API_BASE}/infer`, {
    method: 'POST',
    body: formData,
  })
}
