import {
  AnalysisDetail,
  AnalysisSummary,
  HealthPayload,
  JobStatus,
  LiveModelInfo,
  ModelPerformancePayload,
} from '../types';

const BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

export function resolveApiUrl(path: string | null | undefined): string {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${BASE}${path}`;
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const api = {
  async health(): Promise<HealthPayload> {
    const res = await fetch(`${BASE}/health`, { credentials: 'include' });
    return handleResponse<HealthPayload>(res);
  },

  async initWorkspace(): Promise<void> {
    await fetch(`${BASE}/api/workspace/init`, { method: 'POST', credentials: 'include' });
  },

  async listAnalyses(q?: string, mediaType?: 'image' | 'video'): Promise<{ items: AnalysisSummary[]; total: number }> {
    const params = new URLSearchParams();
    if (q?.trim()) params.set('q', q.trim());
    if (mediaType) params.set('media_type', mediaType);
    const qs = params.toString();
    const res = await fetch(`${BASE}/api/analyses${qs ? `?${qs}` : ''}`, { credentials: 'include' });
    return handleResponse(res);
  },

  async getAnalysis(id: string): Promise<AnalysisDetail> {
    const res = await fetch(`${BASE}/api/analyses/${id}`, { credentials: 'include' });
    return handleResponse(res);
  },

  async renameAnalysis(id: string, title: string): Promise<AnalysisDetail> {
    const res = await fetch(`${BASE}/api/analyses/${id}`, {
      method: 'PATCH',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    });
    return handleResponse(res);
  },

  async deleteAnalysis(id: string): Promise<void> {
    const res = await fetch(`${BASE}/api/analyses/${id}`, {
      method: 'DELETE',
      credentials: 'include',
    });
    return handleResponse(res);
  },

  async analyzeImage(file: File, signal?: AbortSignal): Promise<AnalysisDetail> {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${BASE}/api/analysis/image`, {
      method: 'POST',
      credentials: 'include',
      body: form,
      signal,
    });
    return handleResponse(res);
  },

  async analyzeVideo(file: File, signal?: AbortSignal): Promise<JobStatus> {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${BASE}/api/analysis/video`, {
      method: 'POST',
      credentials: 'include',
      body: form,
      signal,
    });
    return handleResponse(res);
  },

  async getJob(jobId: string): Promise<JobStatus> {
    const res = await fetch(`${BASE}/api/jobs/${jobId}`, { credentials: 'include' });
    return handleResponse(res);
  },

  async downloadReport(id: string, filename?: string): Promise<void> {
    const res = await fetch(`${BASE}/api/analyses/${id}/report`, { credentials: 'include' });
    if (!res.ok) {
      let detail = `Failed to download report (${res.status})`;
      try {
        const j = await res.json();
        if (j?.detail) detail = j.detail;
      } catch {
        // noop
      }
      throw new Error(detail);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename || `TRUEPIXEL_Report_${id.slice(0, 8)}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  async getModels(): Promise<{ models: LiveModelInfo[] }> {
    const res = await fetch(`${BASE}/api/models`, { credentials: 'include' });
    return handleResponse(res);
  },

  async getModelPerformance(): Promise<ModelPerformancePayload> {
    const res = await fetch(`${BASE}/api/models/performance`, { credentials: 'include' });
    return handleResponse(res);
  },
};
