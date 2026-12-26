import { AnalysisSummary } from '../types';

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatTimestamp(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '00:00';
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const secs = Math.floor(s % 60);
  const tenths = Math.floor((s - Math.floor(s)) * 10);
  return tenths > 0
    ? `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`
    : `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatPercent(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatParams(count: number | null | undefined): string {
  if (!count) return 'Not loaded';
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`;
  return String(count);
}

export function verdictMeta(verdict: string | null | undefined): {
  label: string;
  shortLabel: string;
  badgeClass: string;
  dotClass: string;
} {
  switch (verdict) {
    case 'potential_ai_generated':
    case 'ai_generated':
      return {
        label: 'Potential AI-Generated',
        shortLabel: 'AI-Gen',
        badgeClass: 'bg-purple-50 text-purple-700 border-purple-200 dark:bg-purple-950/40 dark:text-purple-300 dark:border-purple-800/60',
        dotClass: 'bg-purple-600',
      };
    case 'potential_localized_manipulation':
      return {
        label: 'Potential Localized Manipulation',
        shortLabel: 'Localized',
        badgeClass: 'bg-orange-50 text-orange-700 border-orange-200 dark:bg-orange-950/40 dark:text-orange-300 dark:border-orange-800/60',
        dotClass: 'bg-orange-500',
      };
    case 'potential_facial_manipulation':
    case 'facial_manipulation':
      return {
        label: 'Potential Facial Manipulation',
        shortLabel: 'Face Manip.',
        badgeClass: 'bg-red-50 text-red-700 border-red-200 dark:bg-red-950/40 dark:text-red-300 dark:border-red-800/60',
        dotClass: 'bg-red-600',
      };
    case 'potential_ai_and_face_manipulation':
      return {
        label: 'Potential AI & Face Manipulation',
        shortLabel: 'AI + Face',
        badgeClass: 'bg-red-50 text-red-700 border-red-200 dark:bg-red-950/40 dark:text-red-300 dark:border-red-800/60',
        dotClass: 'bg-red-600',
      };
    case 'inconclusive':
      return {
        label: 'Inconclusive',
        shortLabel: 'Inconclusive',
        badgeClass: 'bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/40 dark:text-amber-300 dark:border-amber-800/60',
        dotClass: 'bg-amber-500',
      };
    case 'insufficient_speech':
      return {
        label: 'Insufficient Speech',
        shortLabel: 'No Speech',
        badgeClass: 'bg-slate-100 text-slate-700 border-slate-300 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700',
        dotClass: 'bg-slate-400',
      };
    case 'no_detected_anomaly':
    case 'no_anomaly':
    case 'no_anomaly_detected':
      return {
        label: 'No Strong Anomaly Detected',
        shortLabel: 'No Anomaly',
        badgeClass: 'bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/40 dark:text-emerald-300 dark:border-emerald-800/60',
        dotClass: 'bg-emerald-600',
      };
    case 'not_applicable':
      return {
        label: 'Not Applicable',
        shortLabel: 'N/A',
        badgeClass: 'bg-slate-100 text-slate-600 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700',
        dotClass: 'bg-slate-400',
      };
    case 'not_analyzed':
      return {
        label: 'Not Analyzed',
        shortLabel: 'Unavailable',
        badgeClass: 'bg-slate-100 text-slate-600 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700',
        dotClass: 'bg-slate-400',
      };
    default:
      return {
        label: verdict ? verdict.replace(/_/g, ' ') : 'Pending',
        shortLabel: 'Pending',
        badgeClass: 'bg-slate-100 text-slate-600 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700',
        dotClass: 'bg-slate-400',
      };
  }
}

export function groupSessionsByDate(items: AnalysisSummary[]): { label: string; items: AnalysisSummary[] }[] {
  const now = new Date();
  const todayKey = now.toDateString();
  const yest = new Date(now);
  yest.setDate(now.getDate() - 1);
  const yestKey = yest.toDateString();

  const buckets: Record<string, AnalysisSummary[]> = {
    Today: [],
    Yesterday: [],
    'Last 7 Days': [],
    Earlier: [],
  };

  for (const item of items) {
    const d = new Date(item.created_at);
    const key = d.toDateString();
    const diffDays = (now.getTime() - d.getTime()) / (1000 * 60 * 60 * 24);
    if (key === todayKey) buckets.Today.push(item);
    else if (key === yestKey) buckets.Yesterday.push(item);
    else if (diffDays < 7) buckets['Last 7 Days'].push(item);
    else buckets.Earlier.push(item);
  }

  return Object.entries(buckets)
    .filter(([, list]) => list.length > 0)
    .map(([label, list]) => ({ label, items: list }));
}

export function formatRelativeDate(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}
