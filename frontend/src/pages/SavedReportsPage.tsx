import { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AudioLines,
  Download,
  Film,
  FileText,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Search,
  Trash2,
} from 'lucide-react';
import { api, resolveApiUrl } from '../services/api';
import { AnalysisSummary, MediaType } from '../types';
import { formatBytes, formatPercent, formatRelativeDate, verdictMeta } from '../utils/format';
import { ConfirmDialog } from '../components/ConfirmDialog';

interface SavedReportsPageProps {
  history: AnalysisSummary[];
  audioEnabled?: boolean;
  onDeleteSession: (id: string) => Promise<void>;
  onReanalyzeSession: (id: string) => Promise<void>;
}

export function SavedReportsPage({
  history,
  audioEnabled = false,
  onDeleteSession,
  onReanalyzeSession,
}: SavedReportsPageProps) {
  const [filter, setFilter] = useState<'all' | MediaType>('all');
  const [search, setSearch] = useState('');
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [reanalyzingId, setReanalyzingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<AnalysisSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  const showAudioTab = audioEnabled || history.some((h) => h.media_type === 'audio');
  const filterOptions: Array<'all' | MediaType> = showAudioTab
    ? ['all', 'image', 'video', 'audio']
    : ['all', 'image', 'video'];

  const items = history.filter((h) => {
    if (filter !== 'all' && h.media_type !== filter) return false;
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      return (
        h.title.toLowerCase().includes(q) ||
        h.original_filename.toLowerCase().includes(q) ||
        (h.summary_verdict || '').toLowerCase().includes(q)
      );
    }
    return true;
  });

  const download = async (item: AnalysisSummary) => {
    setActionError(null);
    setDownloadingId(item.id);
    try {
      await api.downloadReport(item.id, `REALVISION_Report_${item.id.slice(0, 8)}.pdf`);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'PDF download failed.');
    } finally {
      setDownloadingId(null);
    }
  };

  const reanalyze = async (item: AnalysisSummary) => {
    setActionError(null);
    setReanalyzingId(item.id);
    try {
      await onReanalyzeSession(item.id);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Re-analysis could not be started.');
    } finally {
      setReanalyzingId(null);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-5 px-4 py-6 sm:px-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Saved Reports
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Reopen analyses, re-run with the latest pipeline, or download forensic PDF reports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter reports…"
              className="w-44 rounded-lg border border-slate-200 bg-white py-1.5 pl-8 pr-2.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-[#4F46E5] focus:outline-none dark:border-slate-800 dark:bg-[#111827] dark:text-slate-100"
            />
          </div>

          <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 dark:border-slate-800 dark:bg-[#111827]">
            {filterOptions.map((t) => (
              <button
                key={t}
                onClick={() => setFilter(t)}
                className={`rounded-md px-3 py-1 text-xs font-medium capitalize transition-colors ${
                  filter === t
                    ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                    : 'text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                {t}
              </button>
            ))}
          </div>
        </div>
      </div>

      {actionError && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300">
          {actionError}
        </div>
      )}

      {items.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white px-6 py-16 text-center dark:border-slate-800 dark:bg-[#111827]">
          <FileText className="mx-auto h-8 w-8 text-slate-300 dark:text-slate-600" />
          <h3 className="mt-3 text-sm font-medium text-slate-900 dark:text-slate-100">
            {search.trim() ? 'No matching reports found' : 'No saved analyses yet'}
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Completed forensic analyses appear here automatically.
          </p>
          <Link
            to="/"
            className="mt-4 inline-flex items-center rounded-md bg-[#4F46E5] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#4338CA]"
          >
            Start New Analysis
          </Link>
        </div>
      ) : (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Session</th>
                  <th className="px-4 py-2.5">Type</th>
                  <th className="px-4 py-2.5">Finding</th>
                  <th className="px-4 py-2.5">Peak Score</th>
                  <th className="px-4 py-2.5">Updated</th>
                  <th className="px-4 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {items.map((item) => {
                  const vm = verdictMeta(item.summary_verdict);
                  return (
                    <tr key={item.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                      <td className="px-4 py-3">
                        <Link to={`/analysis/${item.id}`} className="flex items-center gap-3">
                          <div className="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-md border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800">
                            {item.thumbnail_url ? (
                              <img
                                src={resolveApiUrl(item.thumbnail_url)}
                                alt=""
                                className="h-full w-full object-cover"
                              />
                            ) : item.media_type === 'video' ? (
                              <Film className="h-4 w-4 text-slate-400" />
                            ) : item.media_type === 'audio' ? (
                              <AudioLines className="h-4 w-4 text-slate-400" />
                            ) : (
                              <ImageIcon className="h-4 w-4 text-slate-400" />
                            )}
                          </div>
                          <div className="min-w-0">
                            <div className="flex max-w-[220px] items-center gap-1.5">
                              <span className="truncate font-medium text-slate-900 hover:text-[#4F46E5] dark:text-slate-100">
                                {item.title}
                              </span>
                              {item.revision_number && item.revision_number > 1 && (
                                <span className="shrink-0 rounded border border-indigo-200 bg-indigo-50 px-1 py-0.5 text-[9px] font-semibold text-[#4F46E5] dark:border-indigo-900 dark:bg-indigo-950/40 dark:text-indigo-300">
                                  Rev {item.revision_number}
                                </span>
                              )}
                            </div>
                            <div className="text-[11px] text-slate-400">
                              {formatBytes(item.file_size_bytes)}
                              {item.model_version_summary ? ` · ${item.model_version_summary}` : ''}
                            </div>
                          </div>
                        </Link>
                      </td>
                      <td className="px-4 py-3 uppercase text-slate-500">{item.media_type}</td>
                      <td className="px-4 py-3">
                        {item.status === 'completed' ? (
                          <span className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-medium ${vm.badgeClass}`}>
                            {vm.shortLabel}
                          </span>
                        ) : (
                          <span className="text-[11px] capitalize text-slate-500">{item.status}</span>
                        )}
                      </td>
                      <td className="px-4 py-3 tabular-nums text-slate-700 dark:text-slate-300">
                        {formatPercent(item.summary_confidence)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-slate-500 dark:text-slate-400">
                        {formatRelativeDate(item.updated_at || item.created_at)}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center justify-end gap-1.5">
                          {item.status === 'completed' && (
                            <button
                              onClick={() => reanalyze(item)}
                              disabled={Boolean(reanalyzingId) || item.has_original_media === false}
                              title={
                                item.has_original_media === false
                                  ? 'Original media file unavailable'
                                  : 'Re-analyze with latest pipeline'
                              }
                              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                            >
                              {reanalyzingId === item.id ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <RefreshCw className="h-3 w-3" />
                              )}
                              Re-analyze
                            </button>
                          )}
                          {item.status === 'completed' && (
                            <button
                              onClick={() => download(item)}
                              disabled={downloadingId === item.id}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                            >
                              {downloadingId === item.id ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Download className="h-3 w-3" />
                              )}
                              PDF
                            </button>
                          )}
                          <button
                            onClick={() => setDeleteTarget(item)}
                            className="rounded-md p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40 dark:hover:text-red-400"
                            aria-label="Delete session"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete analysis session?"
        description={`This will permanently remove "${deleteTarget?.title ?? ''}" and its saved artifacts.`}
        confirmLabel="Delete permanently"
        onConfirm={async () => {
          if (!deleteTarget) return;
          setDeleting(true);
          try {
            await onDeleteSession(deleteTarget.id);
            setDeleteTarget(null);
          } finally {
            setDeleting(false);
          }
        }}
        onCancel={() => setDeleteTarget(null)}
        busy={deleting}
      />
    </div>
  );
}
