import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertCircle,
  AudioLines,
  Check,
  Download,
  Film,
  History,
  Image as ImageIcon,
  Info,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import { api, DuplicateTitleApiError, resolveApiUrl } from '../services/api';
import { AnalysisDetail, ForensicEvidence, RevisionsResponse, VideoSegment } from '../types';
import {
  formatBytes,
  formatParams,
  formatPercent,
  formatRelativeDate,
  formatTimestamp,
  verdictMeta,
} from '../utils/format';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DuplicateNameModal } from '../components/DuplicateNameModal';
import { VideoDurationDonut } from '../components/VideoDurationDonut';
import { computeVideoDurationBreakdown } from '../utils/videoBreakdown';

interface AnalysisPageProps {
  onTitleChange: (title: string) => void;
  onHeaderActions: (node: React.ReactNode) => void;
  onHistoryRefresh: () => Promise<void>;
  onDeleteSession: (id: string) => Promise<void>;
  onRenameSession: (id: string, title: string) => Promise<void>;
  onReanalyzeSession: (id: string) => Promise<void>;
}

const TIMELINE_COLORS: Record<string, string> = {
  no_anomaly: '#10B981',
  facial_manipulation: '#EF4444',
  ai_generated: '#8B5CF6',
  inconclusive: '#F59E0B',
  not_analyzed: '#94A3B8',
};

const TIMELINE_LABELS: Record<string, string> = {
  no_anomaly: 'No anomaly detected (sampled)',
  facial_manipulation: 'Potential facial manipulation',
  ai_generated: 'Potential AI-generated',
  inconclusive: 'Inconclusive',
  not_analyzed: 'Not analyzed',
};

export function AnalysisPage({
  onTitleChange,
  onHeaderActions,
  onHistoryRefresh,
  onDeleteSession,
  onRenameSession,
  onReanalyzeSession,
}: AnalysisPageProps) {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [data, setData] = useState<AnalysisDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [downloading, setDownloading] = useState(false);

  // Rename state & duplicate modal
  const [renaming, setRenaming] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const [dupModal, setDupModal] = useState<{
    open: boolean;
    message: string;
    attempted: string;
    suggestions: string[];
  }>({ open: false, message: '', attempted: '', suggestions: [] });
  const [dupBusy, setDupBusy] = useState(false);

  // Re-analysis & revision history state
  const [reanalyzing, setReanalyzing] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [revisions, setRevisions] = useState<RevisionsResponse | null>(null);

  // Delete confirm
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);

  // Image forensic visual controls
  const [visualTab, setVisualTab] = useState<'overlay' | 'regional' | 'compare' | 'ela' | 'fft' | 'noise'>('overlay');
  const [heatmapSource, setHeatmapSource] = useState<'ai' | 'face'>('ai');
  const [overlayOpacity, setOverlayOpacity] = useState(0.5);

  // Video/Audio player seeking
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [activeSegId, setActiveSegId] = useState<string | null>(null);
  const [showSegHeatmap, setShowSegHeatmap] = useState(false);
  const [audioVisualTab, setAudioVisualTab] = useState<'waveform' | 'spectrogram'>('waveform');

  // Missing media fallback state (legacy records or deleted artifacts)
  const [mediaError, setMediaError] = useState(false);
  const [heatmapError, setHeatmapError] = useState(false);

  const load = async (targetId: string) => {
    setLoading(true);
    setError(null);
    setActionError(null);
    setData(null);
    setRevisions(null);
    setMediaError(false);
    setHeatmapError(false);
    setActiveSegId(null);
    try {
      const detail = await api.getAnalysis(targetId);
      setData(detail);
      setTitleDraft(detail.title || detail.original_filename || 'Untitled Analysis');
      onTitleChange(detail.title || detail.original_filename || 'Untitled Analysis');
      // Pick available heatmap source cleanly
      const evItems = Array.isArray(detail.evidence_items) ? detail.evidence_items : [];
      const hasAiHm = evItems.some((e) => e.evidence_type === 'ai_heatmap');
      const hasFaceHm = evItems.some((e) => e.evidence_type === 'face_gradcam');
      setHeatmapSource(hasAiHm ? 'ai' : hasFaceHm ? 'face' : 'ai');
      // Fetch revision lineage non-blockingly
      api.getRevisions(targetId).then(setRevisions).catch(() => setRevisions(null));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load analysis session.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (id) load(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  // Poll if viewing an in-progress video job
  useEffect(() => {
    if (!data || !['pending', 'processing'].includes(data.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await api.getAnalysis(data.id);
        setData(updated);
        if (updated.status === 'completed' || updated.status === 'failed') {
          window.clearInterval(timer);
          await onHistoryRefresh();
        }
      } catch {
        // ignore transient poll failure
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [data, onHistoryRefresh]);

  const handleDownload = async () => {
    if (!data) return;
    setDownloading(true);
    try {
      await api.downloadReport(data.id, `REALVISION_Report_${data.id.slice(0, 8)}.pdf`);
      await onHistoryRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Report download failed.');
    } finally {
      setDownloading(false);
    }
  };

  useEffect(() => {
    if (!data) {
      onHeaderActions(null);
      return;
    }
    onHeaderActions(
      <div className="flex items-center gap-2">
        {data.status === 'completed' && (
          <button
            onClick={handleDownload}
            disabled={downloading}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {downloading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">Export PDF</span>
          </button>
        )}
      </div>
    );
    return () => onHeaderActions(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, downloading]);

  const evMap = useMemo(() => {
    const map: Record<string, ForensicEvidence> = {};
    const items = Array.isArray(data?.evidence_items) ? data.evidence_items : [];
    for (const item of items) {
      if (item && item.evidence_type) {
        map[item.evidence_type] = item;
      }
    }
    return map;
  }, [data]);

  // Derived video values and breakdown MUST be computed before any early return
  // (React Rules of Hooks: calling useMemo after conditional returns crashes the page).
  const safeResults = Array.isArray(data?.results) ? data.results : [];
  const safeVideoSegments = Array.isArray(data?.video_segments) ? data.video_segments : [];
  const safeMeta = (data?.metadata_json && typeof data.metadata_json === 'object' ? data.metadata_json : {}) as Record<string, unknown>;
  const rawTotalDuration = Number(safeMeta.duration_s ?? 0);
  const totalDuration = Number.isFinite(rawTotalDuration) && rawTotalDuration > 0 ? rawTotalDuration : 0;

  const durationBreakdown = useMemo(
    () =>
      (data?.media_type === 'video' || data?.media_type === 'audio') &&
      (safeVideoSegments.length > 0 || totalDuration > 0)
        ? computeVideoDurationBreakdown(safeVideoSegments, totalDuration)
        : [],
    [data?.media_type, safeVideoSegments, totalDuration]
  );

  // Embedded audio breakdown for combined video/audio analyses (called before early returns!)
  const embeddedAudio = (safeMeta.embedded_audio && typeof safeMeta.embedded_audio === 'object'
    ? safeMeta.embedded_audio
    : null) as Record<string, unknown> | null;
  const embeddedAudioSegs = useMemo(
    () =>
      (Array.isArray(embeddedAudio?.segments) ? embeddedAudio.segments : []).map((s, idx) => ({
        id: `emb_audio_${idx}`,
        start_time_s: Number((s as Record<string, unknown>).start_time_s ?? 0),
        end_time_s: Number((s as Record<string, unknown>).end_time_s ?? 0),
        category: String((s as Record<string, unknown>).category ?? 'not_analyzed'),
        frame_count: 1,
        avg_ai_score: typeof (s as Record<string, unknown>).avg_ai_score === 'number' ? Number((s as Record<string, unknown>).avg_ai_score) : null,
        avg_deepfake_score: null,
        max_score: typeof (s as Record<string, unknown>).max_score === 'number' ? Number((s as Record<string, unknown>).max_score) : null,
        representative_frame_url: null,
        representative_heatmap_url: null,
        representative_timestamp_s: Number((s as Record<string, unknown>).start_time_s ?? 0),
        notes: (s as Record<string, unknown>).notes ? String((s as Record<string, unknown>).notes) : null,
      })),
    [embeddedAudio]
  );
  const embeddedAudioDur =
    typeof embeddedAudio?.duration_s === 'number' && embeddedAudio.duration_s > 0
      ? embeddedAudio.duration_s
      : totalDuration;
  const embeddedAudioBreakdown = useMemo(
    () =>
      data?.media_type === 'video' && embeddedAudioSegs.length > 0
        ? computeVideoDurationBreakdown(embeddedAudioSegs, embeddedAudioDur)
        : [],
    [data?.media_type, embeddedAudioSegs, embeddedAudioDur]
  );
  const syncDna = (safeMeta.sync_dna && typeof safeMeta.sync_dna === 'object'
    ? safeMeta.sync_dna
    : null) as Record<string, unknown> | null;

  const seekTo = (seg: VideoSegment) => {
    setActiveSegId(seg.id);
    const target = Math.max(0, seg.representative_timestamp_s ?? seg.start_time_s);
    if (videoRef.current) {
      videoRef.current.currentTime = target;
      videoRef.current.pause();
    }
    if (audioRef.current) {
      audioRef.current.currentTime = Math.max(0, seg.start_time_s);
      audioRef.current.pause();
    }
  };

  const commitRename = async (titleOverride?: string) => {
    if (!data) return;
    const trimmed = (titleOverride ?? titleDraft).trim();
    if (!trimmed || trimmed === data.title) {
      setRenaming(false);
      setTitleDraft(data.title);
      return;
    }
    setActionError(null);
    try {
      await onRenameSession(data.id, trimmed);
      setRenaming(false);
      setDupModal((d) => ({ ...d, open: false }));
      setData({ ...data, title: trimmed });
      onTitleChange(trimmed);
    } catch (err) {
      if (err instanceof DuplicateTitleApiError) {
        setRenaming(false);
        setDupModal({
          open: true,
          message: err.message,
          attempted: trimmed,
          suggestions: err.suggestions,
        });
      } else {
        setRenaming(false);
        setActionError(err instanceof Error ? err.message : 'Failed to rename analysis.');
      }
    }
  };

  const handleReanalyze = async () => {
    if (!data || reanalyzing) return;
    setActionError(null);
    setReanalyzing(true);
    try {
      await onReanalyzeSession(data.id);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Re-analysis could not be started.');
    } finally {
      setReanalyzing(false);
    }
  };

  const confirmDelete = async () => {
    if (!data) return;
    setDeleting(true);
    try {
      await onDeleteSession(data.id);
      navigate('/');
    } finally {
      setDeleting(false);
    }
  };

  if (loading) {
    return (
      <div className="mx-auto max-w-5xl space-y-4 px-4 py-8 sm:px-6">
        <div className="h-24 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#111827]" />
        <div className="h-96 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#111827]" />
      </div>
    );
  }

  if (error || !data) {
    const isNotFound = /not found|404/i.test(error || '');
    return (
      <div className="mx-auto max-w-2xl px-4 py-16 text-center">
        <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-red-50 text-red-600 dark:bg-red-950/40">
          <AlertCircle className="h-5 w-5" />
        </div>
        <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          {isNotFound ? 'Analysis not found' : 'Unable to load analysis'}
        </h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          {error || 'This saved analysis session could not be found.'}
        </p>
        <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
          {id && !isNotFound && (
            <button
              onClick={() => load(id)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              Retry
            </button>
          )}
          <button
            onClick={() => navigate('/')}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#4F46E5] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#4338CA]"
          >
            <Plus className="h-3.5 w-3.5" /> New Analysis
          </button>
        </div>
      </div>
    );
  }

  const vm = verdictMeta(data.summary_verdict);
  const originalUrl = resolveApiUrl(data.media_url);
  const rawHeatmapUrl = resolveApiUrl(
    heatmapSource === 'face' ? evMap.face_gradcam?.visualization_url : evMap.ai_heatmap?.visualization_url
  );
  const aiModelResult = safeResults.find((r) => r.task === 'ai_generated');
  const hasAiHm = Boolean(evMap.ai_heatmap?.visualization_url);
  const hasFaceHm = Boolean(evMap.face_gradcam?.visualization_url);
  const elaEv = evMap.ela;
  const fftEv = evMap.fft;
  const noiseEv = evMap.noise_consistency;
  const exifEv = evMap.exif;
  const regEv = evMap.regional_score_map;
  const regMeasurements = (regEv?.measurements && typeof regEv.measurements === 'object' ? regEv.measurements : {}) as Record<string, unknown>;
  const regRegions = (Array.isArray(regMeasurements.regions) ? regMeasurements.regions : []) as Array<Record<string, unknown>>;
  const exifMeasurements = (exifEv?.measurements && typeof exifEv.measurements === 'object' ? exifEv.measurements : {}) as Record<string, unknown>;
  const exifFields = (exifMeasurements.fields && typeof exifMeasurements.fields === 'object' ? exifMeasurements.fields : {}) as Record<string, string>;

  const analyzedFrames = Number.isFinite(Number(safeMeta.analyzed_frames)) ? Number(safeMeta.analyzed_frames) : 0;
  const flaggedFrames = safeMeta.flagged_frames !== undefined && safeMeta.flagged_frames !== null && Number.isFinite(Number(safeMeta.flagged_frames))
    ? Number(safeMeta.flagged_frames)
    : null;
  const inconclusiveDur = safeMeta.inconclusive_duration_s !== undefined && safeMeta.inconclusive_duration_s !== null && Number.isFinite(Number(safeMeta.inconclusive_duration_s))
    ? Number(safeMeta.inconclusive_duration_s)
    : null;
  const sceneCount = safeMeta.scene_count !== undefined && safeMeta.scene_count !== null && Number.isFinite(Number(safeMeta.scene_count))
    ? Number(safeMeta.scene_count)
    : null;
  const avgAiScore = typeof safeMeta.avg_ai_score === 'number' && Number.isFinite(safeMeta.avg_ai_score) ? safeMeta.avg_ai_score : null;
  const sampleFps = Number.isFinite(Number(safeMeta.sample_fps)) && Number(safeMeta.sample_fps) > 0 ? Number(safeMeta.sample_fps) : 1;
  const suspDuration = Number.isFinite(Number(safeMeta.suspicious_duration_s)) ? Number(safeMeta.suspicious_duration_s) : 0;
  const suspiciousSegments = safeVideoSegments.filter((s) =>
    ['ai_generated', 'facial_manipulation', 'inconclusive'].includes(s.category)
  );

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-6 sm:px-6">
      {/* Header Summary Card */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                {data.media_type === 'video' ? <Film className="h-3 w-3" /> : data.media_type === 'audio' ? <AudioLines className="h-3 w-3" /> : <ImageIcon className="h-3 w-3" />}
                {data.media_type.toUpperCase()}
              </span>
              {data.revision_number && data.revision_number > 1 && (
                <span className="inline-flex items-center rounded border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-[#4F46E5] dark:border-indigo-900/60 dark:bg-indigo-950/40 dark:text-indigo-300">
                  Rev {data.revision_number}
                </span>
              )}
              {data.status === 'completed' && (
                <span className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium ${vm.badgeClass}`}>
                  <span className={`h-1.5 w-1.5 rounded-full ${vm.dotClass}`} />
                  {vm.label}
                </span>
              )}
              {data.status === 'failed' && (
                <span className="inline-flex items-center gap-1 rounded border border-red-200 bg-red-50 px-2 py-0.5 text-[11px] font-medium text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
                  Failed
                </span>
              )}
            </div>

            {renaming ? (
              <div className="flex items-center gap-2 pt-0.5">
                <input
                  autoFocus
                  value={titleDraft}
                  onChange={(e) => setTitleDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') commitRename();
                    if (e.key === 'Escape') setRenaming(false);
                  }}
                  className="w-full max-w-sm rounded-md border border-[#4F46E5] bg-white px-2.5 py-1 text-base font-semibold text-slate-900 focus:outline-none dark:bg-slate-900 dark:text-slate-100"
                />
                <button
                  onClick={() => commitRename()}
                  className="rounded-md bg-[#4F46E5] p-1.5 text-white hover:bg-[#4338CA]"
                  aria-label="Save title"
                >
                  <Check className="h-4 w-4" />
                </button>
              </div>
            ) : (
              <h2 className="truncate text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
                {data.explanation_json?.headline || data.title}
              </h2>
            )}

            <p className="text-xs text-slate-500 dark:text-slate-400">
              {data.original_filename} · {formatBytes(data.file_size_bytes)} · {formatRelativeDate(data.created_at)}
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
            {data.status === 'completed' && (
              <button
                onClick={handleReanalyze}
                disabled={reanalyzing || data.has_original_media === false}
                title={
                  data.has_original_media === false
                    ? 'Original uploaded media is unavailable. Please upload again.'
                    : 'Re-run latest active pipeline while preserving this result'
                }
                className="inline-flex items-center gap-1.5 rounded-md border border-indigo-200 bg-indigo-50/70 px-2.5 py-1.5 text-xs font-medium text-[#4F46E5] hover:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-50 dark:border-indigo-900/60 dark:bg-indigo-950/30 dark:text-indigo-300 dark:hover:bg-indigo-900/50"
              >
                {reanalyzing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                Re-analyze
              </button>
            )}
            <button
              onClick={() => {
                setTitleDraft(data.title);
                setRenaming(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Pencil className="h-3.5 w-3.5" /> Rename
            </button>
            {data.status === 'completed' && (
              <button
                onClick={handleDownload}
                disabled={downloading}
                className="inline-flex items-center gap-1.5 rounded-md bg-[#4F46E5] px-2.5 py-1.5 text-xs font-medium text-white hover:bg-[#4338CA] disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" /> PDF Report
              </button>
            )}
            <button
              onClick={() => setConfirmOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-red-600 hover:bg-red-50 dark:border-slate-700 dark:bg-slate-900 dark:text-red-400 dark:hover:bg-red-950/30"
            >
              <Trash2 className="h-3.5 w-3.5" /> Delete
            </button>
          </div>
        </div>

        {actionError && (
          <div className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300">
            {actionError}
          </div>
        )}

        {data.status === 'completed' && !(data.metadata_json as Record<string, unknown> | null)?.decision_engine_version && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/35 dark:text-amber-200">
            <span>
              <strong>Historical analysis version:</strong> Saved before <strong>REALVISION 3.1</strong>{' '}
              (YuNet multi-face quality gate + secondary CF regional verification). Downloading its PDF does not re-run AI inference.
            </span>
            {data.has_original_media !== false && (
              <button
                type="button"
                onClick={handleReanalyze}
                disabled={reanalyzing}
                className="rounded-md bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
              >
                Re-analyze with v3.1
              </button>
            )}
          </div>
        )}

        {/* Pending / processing progress */}
        {(data.status === 'pending' || data.status === 'processing') && (
          <div className="mt-4 space-y-2 rounded-lg border border-indigo-200 bg-indigo-50/50 p-3 dark:border-indigo-900/60 dark:bg-indigo-950/20">
            <div className="flex items-center justify-between text-xs font-medium text-indigo-800 dark:text-indigo-300">
              <span className="flex items-center gap-2">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                {data.progress_stage || 'Processing media…'}
              </span>
              <span>{data.progress}%</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-indigo-100 dark:bg-indigo-950">
              <div className="h-full rounded-full bg-[#4F46E5] transition-all" style={{ width: `${Math.max(4, data.progress)}%` }} />
            </div>
          </div>
        )}

        {data.status === 'failed' && data.error_message && (
          <div className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300">
            {data.error_message}
          </div>
        )}

        {/* Model Results Strip */}
        {safeResults.length > 0 && (
          <div className="mt-5 grid gap-3 sm:grid-cols-2">
            {safeResults.map((r) => {
              const rd = (r.result_data && typeof r.result_data === 'object' ? r.result_data : {}) as Record<string, unknown>;
              const fakeProb = typeof rd.fake_probability === 'number' && Number.isFinite(rd.fake_probability) ? rd.fake_probability : null;
              const maxFakeProb = typeof rd.max_fake_probability === 'number' && Number.isFinite(rd.max_fake_probability) ? rd.max_fake_probability : null;
              const scoreToShow = fakeProb ?? maxFakeProb;
              const rm = verdictMeta(r.prediction || r.status);
              return (
                <div
                  key={r.id}
                  className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3.5 dark:border-slate-800 dark:bg-slate-900/60"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      {r.task === 'ai_generated'
                        ? 'AI-Generated Detector'
                        : r.task === 'audio_deepfake'
                        ? 'Audio Deepfake Detector'
                        : 'Facial Deepfake Detector'}
                    </span>
                    <span className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium ${rm.badgeClass}`}>
                      {rm.shortLabel}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-baseline justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">{r.model_name || 'Unknown model'}</span>
                    <span className="text-lg font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                      {scoreToShow !== null ? formatPercent(scoreToShow) : '—'}
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                    {r.model_version && <span>v{r.model_version.replace(/^v/i, '')}</span>}
                    {typeof r.threshold === 'number' && Number.isFinite(r.threshold) && <span>Threshold: {r.threshold.toFixed(2)}</span>}
                    {typeof r.inference_duration_ms === 'number' && Number.isFinite(r.inference_duration_ms) && <span>{r.inference_duration_ms.toFixed(0)} ms</span>}
                    {typeof rd.parameter_count === 'number' && <span>{formatParams(rd.parameter_count)} params</span>}
                  </div>
                  {typeof rd.cf_fake_probability === 'number' && typeof rd.dima806_fake_probability === 'number' && (
                    <div className="mt-1 space-y-1 text-[11px] text-slate-500 dark:text-slate-400">
                      <div className="flex flex-wrap gap-x-3 gap-y-0.5">
                        <span>
                          CF: <strong className="text-slate-700 dark:text-slate-300">{formatPercent(rd.cf_fake_probability)}</strong>
                          {typeof rd.cf_calibrated_probability === 'number' && ` (cal ${formatPercent(rd.cf_calibrated_probability)})`}
                        </span>
                        <span>
                          dima806: <strong className="text-slate-700 dark:text-slate-300">{formatPercent(rd.dima806_fake_probability)}</strong>
                          {typeof rd.dima806_calibrated_probability === 'number' && ` (cal ${formatPercent(rd.dima806_calibrated_probability)})`}
                        </span>
                      </div>
                      {Boolean(rd.high_disagreement) && typeof rd.disagreement_gap === 'number' && (
                        <div className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-[10px] font-medium text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-300">
                          High model disagreement ({formatPercent(rd.disagreement_gap)} gap) — interpret cautiously.
                        </div>
                      )}
                    </div>
                  )}
                  {scoreToShow !== null && (
                    <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${Math.min(100, Math.max(1, scoreToShow * 100))}%`,
                          backgroundColor:
                            r.prediction === 'potential_facial_manipulation'
                              ? '#EF4444'
                              : r.prediction === 'potential_ai_generated'
                              ? '#8B5CF6'
                              : r.prediction === 'inconclusive'
                              ? '#F59E0B'
                              : '#10B981',
                        }}
                      />
                    </div>
                  )}
                  {r.status === 'not_applicable' && (
                    <p className="mt-1.5 text-[11px] text-slate-500">
                      No human face detected; face-specific detector was skipped.
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* IMAGE FORENSICS WORKSPACE */}
      {data.media_type === 'image' && data.status === 'completed' && (
        <>
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
            <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Visual Evidence</h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Heatmaps show regions influencing model predictions and do not independently prove manipulation.
                </p>
              </div>
              <div className="flex flex-wrap gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-slate-900">
                {[
                  { id: 'overlay', label: 'Overlay' },
                  ...(regEv ? [{ id: 'regional', label: 'Regional Map' }] : []),
                  { id: 'compare', label: 'Compare' },
                  { id: 'ela', label: 'ELA' },
                  { id: 'fft', label: '2D FFT' },
                  { id: 'noise', label: 'Noise Map' },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setVisualTab(tab.id as typeof visualTab)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                      visualTab === tab.id
                        ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-100'
                        : 'text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Heatmap source & opacity bar */}
            {(visualTab === 'overlay' || visualTab === 'compare') && (hasAiHm || hasFaceHm) && (
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-[#F8FAFC] px-3 py-2 dark:border-slate-800 dark:bg-slate-900/50">
                <div className="flex items-center gap-2 text-xs">
                  <span className="font-medium text-slate-600 dark:text-slate-300">Source:</span>
                  {hasAiHm && (
                    <button
                      onClick={() => setHeatmapSource('ai')}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                        heatmapSource === 'ai'
                          ? 'bg-[#4F46E5] text-white'
                          : 'bg-slate-200/70 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      Model Attribution
                    </button>
                  )}
                  {hasFaceHm && (
                    <button
                      onClick={() => setHeatmapSource('face')}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                        heatmapSource === 'face'
                          ? 'bg-[#4F46E5] text-white'
                          : 'bg-slate-200/70 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      Face Grad-CAM
                    </button>
                  )}
                </div>

                {visualTab === 'overlay' && (
                  <div className="flex items-center gap-2.5 text-xs">
                    <label htmlFor="opacity-slider" className="text-slate-600 dark:text-slate-300">
                      Overlay Opacity
                    </label>
                    <input
                      id="opacity-slider"
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={overlayOpacity}
                      onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                      className="tp-slider w-28"
                    />
                    <span className="w-9 text-right tabular-nums text-slate-500">
                      {Math.round(overlayOpacity * 100)}%
                    </span>
                  </div>
                )}
              </div>
            )}

            {/* Viewer surface */}
            {visualTab === 'overlay' && (
              <div className="relative mx-auto flex max-h-[520px] min-h-[180px] max-w-3xl items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-slate-950/5 dark:border-slate-800 dark:bg-slate-950">
                {originalUrl && !mediaError ? (
                  <img
                    src={originalUrl}
                    alt="Original"
                    onError={() => setMediaError(true)}
                    className="max-h-[520px] w-full object-contain"
                  />
                ) : (
                  <div className="px-4 py-12 text-center text-xs text-slate-500 dark:text-slate-400">
                    Uploaded media file is unavailable for this saved analysis.
                  </div>
                )}
                {rawHeatmapUrl && !heatmapError && !mediaError && (
                  <img
                    src={rawHeatmapUrl}
                    alt="Influence Heatmap"
                    onError={() => setHeatmapError(true)}
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain mix-blend-multiply dark:mix-blend-screen"
                    style={{ opacity: overlayOpacity }}
                  />
                )}
              </div>
            )}

            {visualTab === 'regional' && regEv && (
              <div className="space-y-3">
                <div className="mx-auto max-w-3xl overflow-hidden rounded-lg border border-slate-200 bg-slate-950 dark:border-slate-800">
                  <img
                    src={resolveApiUrl(regEv.visualization_url)}
                    alt="Multi-Scale Regional Detector Score Map"
                    className="max-h-[480px] w-full object-contain"
                  />
                </div>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">{regEv.explanation}</p>
                {regRegions.length > 0 && (
                  <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                        <tr>
                          <th className="px-3 py-1.5">Region</th>
                          <th className="px-3 py-1.5">Type</th>
                          <th className="px-3 py-1.5">BBox [x1,y1,x2,y2]</th>
                          <th className="px-3 py-1.5">Detector Score</th>
                          <th className="px-3 py-1.5">Breakdown</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                        {regRegions.map((reg, i) => (
                          <tr key={i}>
                            <td className="px-3 py-1.5 font-medium text-slate-900 dark:text-slate-100">{String(reg.label)}</td>
                            <td className="px-3 py-1.5 text-slate-600 dark:text-slate-300">{String(reg.kind).replace(/_/g, ' ')}</td>
                            <td className="px-3 py-1.5 font-mono text-[11px] text-slate-500">{JSON.stringify(reg.bbox)}</td>
                            <td className="px-3 py-1.5 font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                              {formatPercent(Number(reg.score ?? 0))}
                            </td>
                            <td className="px-3 py-1.5 tabular-nums text-slate-600 dark:text-slate-300">
                              {typeof reg.dima806_score === 'number'
                                ? `${formatPercent(Number(reg.cf_score ?? 0))} / ${formatPercent(reg.dima806_score)}`
                                : `Active model (${formatPercent(Number(reg.cf_score ?? reg.score ?? 0))})`}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {visualTab === 'compare' && (
              <div className="grid gap-3 md:grid-cols-2">
                <figure className="space-y-1.5">
                  <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-950/5 dark:border-slate-800 dark:bg-slate-950">
                    <img src={originalUrl} alt="Original" className="h-[340px] w-full object-contain" />
                  </div>
                  <figcaption className="text-center text-xs text-slate-500">Original Image</figcaption>
                </figure>
                <figure className="space-y-1.5">
                  <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-950/5 dark:border-slate-800 dark:bg-slate-950">
                    {rawHeatmapUrl ? (
                      <img src={rawHeatmapUrl} alt="Model Heatmap" className="h-[340px] w-full object-contain" />
                    ) : (
                      <div className="flex h-[340px] items-center justify-center text-xs text-slate-400">
                        Heatmap unavailable
                      </div>
                    )}
                  </div>
                  <figcaption className="text-center text-xs text-slate-500">
                    {heatmapSource === 'face'
                      ? 'EfficientNet-B4 Grad-CAM (conv_head)'
                      : `${aiModelResult?.model_name || 'AI Model'} Attribution`}
                  </figcaption>
                </figure>
              </div>
            )}

            {visualTab === 'ela' && elaEv && (
              <div className="space-y-3">
                <div className="mx-auto max-w-3xl overflow-hidden rounded-lg border border-slate-200 bg-black dark:border-slate-800">
                  <img
                    src={resolveApiUrl(elaEv.visualization_url)}
                    alt="Error Level Analysis"
                    className="max-h-[460px] w-full object-contain"
                  />
                </div>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">{elaEv.explanation}</p>
              </div>
            )}

            {visualTab === 'fft' && fftEv && (
              <div className="space-y-3">
                <div className="mx-auto max-w-md overflow-hidden rounded-lg border border-slate-200 bg-black dark:border-slate-800">
                  <img
                    src={resolveApiUrl(fftEv.visualization_url)}
                    alt="2D FFT Spectrum"
                    className="max-h-[420px] w-full object-contain"
                  />
                </div>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">{fftEv.explanation}</p>
              </div>
            )}

            {visualTab === 'noise' && noiseEv && (
              <div className="space-y-3">
                <div className="mx-auto max-w-3xl overflow-hidden rounded-lg border border-slate-200 bg-black dark:border-slate-800">
                  <img
                    src={resolveApiUrl(noiseEv.visualization_url)}
                    alt="Noise Residual Consistency Map"
                    className="max-h-[460px] w-full object-contain"
                  />
                </div>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">{noiseEv.explanation}</p>
              </div>
            )}
          </section>

          {/* Forensic Measurements & EXIF */}
          <section className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Traditional Forensic Signals</h3>
              <div className="mt-3 space-y-3 text-xs">
                {elaEv?.measurements && (
                  <div className="rounded-lg border border-slate-100 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/50">
                    <div className="font-semibold text-slate-800 dark:text-slate-200">Error Level Analysis (JPEG Q=90)</div>
                    <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 text-slate-600 dark:text-slate-400">
                      <span>Mean error: {String(elaEv.measurements.mean_error)}</span>
                      <span>P95 error: {String(elaEv.measurements.p95_error)}</span>
                      <span>Block CV: {String(elaEv.measurements.block_cv)}</span>
                      <span>Outlier blocks: {formatPercent(Number(elaEv.measurements.outlier_block_ratio ?? 0))}</span>
                    </div>
                  </div>
                )}
                {fftEv?.measurements && (
                  <div className="rounded-lg border border-slate-100 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/50">
                    <div className="font-semibold text-slate-800 dark:text-slate-200">2D FFT Frequency Spectrum</div>
                    <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 text-slate-600 dark:text-slate-400">
                      <span>Low energy: {formatPercent(Number(fftEv.measurements.low_freq_energy_ratio ?? 0))}</span>
                      <span>Mid energy: {formatPercent(Number(fftEv.measurements.mid_freq_energy_ratio ?? 0))}</span>
                      <span>High energy: {formatPercent(Number(fftEv.measurements.high_freq_energy_ratio ?? 0))}</span>
                      <span>Peak z-score: {String(fftEv.measurements.outer_band_peak_zscore)}</span>
                    </div>
                  </div>
                )}
                {noiseEv?.measurements && (
                  <div className="rounded-lg border border-slate-100 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/50">
                    <div className="font-semibold text-slate-800 dark:text-slate-200">Laplacian Noise Residual (cue)</div>
                    <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 text-slate-600 dark:text-slate-400">
                      <span>Grid: {String(noiseEv.measurements.grid_blocks)}</span>
                      <span>Median res.: {String(noiseEv.measurements.median_residual)}</span>
                      <span>Noise CV: {String(noiseEv.measurements.noise_cv)}</span>
                      <span>Outlier blocks: {formatPercent(Number(noiseEv.measurements.outlier_block_ratio ?? 0))}</span>
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">EXIF Metadata</h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{exifEv?.explanation}</p>
              <div className="mt-3 max-h-60 overflow-y-auto rounded-lg border border-slate-200 dark:border-slate-800">
                <table className="w-full text-left text-xs">
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    <tr>
                      <td className="bg-slate-50 px-3 py-1.5 font-medium text-slate-600 dark:bg-slate-900 dark:text-slate-400">Format</td>
                      <td className="px-3 py-1.5 text-slate-800 dark:text-slate-200">{String(exifMeasurements.format ?? '—')}</td>
                    </tr>
                    <tr>
                      <td className="bg-slate-50 px-3 py-1.5 font-medium text-slate-600 dark:bg-slate-900 dark:text-slate-400">Dimensions</td>
                      <td className="px-3 py-1.5 text-slate-800 dark:text-slate-200">{String(exifMeasurements.dimensions ?? '—')}</td>
                    </tr>
                    <tr>
                      <td className="bg-slate-50 px-3 py-1.5 font-medium text-slate-600 dark:bg-slate-900 dark:text-slate-400">Color Mode</td>
                      <td className="px-3 py-1.5 text-slate-800 dark:text-slate-200">{String(exifMeasurements.color_mode ?? '—')}</td>
                    </tr>
                    <tr>
                      <td className="bg-slate-50 px-3 py-1.5 font-medium text-slate-600 dark:bg-slate-900 dark:text-slate-400">GPS Privacy</td>
                      <td className="px-3 py-1.5 text-slate-800 dark:text-slate-200">
                        {exifMeasurements.gps_metadata_redacted ? 'Present & redacted' : 'None detected'}
                      </td>
                    </tr>
                    {Object.entries(exifFields).map(([k, v]) => (
                      <tr key={k}>
                        <td className="bg-slate-50 px-3 py-1.5 font-medium text-slate-600 dark:bg-slate-900 dark:text-slate-400">{k}</td>
                        <td className="break-all px-3 py-1.5 text-slate-800 dark:text-slate-200">{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </>
      )}

      {/* AUDIO FORENSICS WORKSPACE */}
      {data.media_type === 'audio' && data.status === 'completed' && (
        <section className="space-y-5">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Audio Playback &amp; Forensics</h3>
              <div className="flex flex-wrap gap-3 text-xs text-slate-500 dark:text-slate-400">
                <span>Duration: <strong className="text-slate-800 dark:text-slate-200">{totalDuration.toFixed(2)}s</strong></span>
                <span>Format: <strong className="text-slate-800 dark:text-slate-200">{String(safeMeta.format ?? 'AUDIO')}</strong></span>
                <span>Sample Rate: <strong className="text-slate-800 dark:text-slate-200">{String(safeMeta.original_sample_rate ?? 16000)} Hz</strong></span>
                {safeMeta.decoder ? <span>Decoder: <strong className="text-slate-800 dark:text-slate-200">{String(safeMeta.decoder)}</strong></span> : null}
                {typeof safeMeta.avg_audio_score === 'number' && (
                  <span>Mean score: <strong className="text-slate-800 dark:text-slate-200">{formatPercent(safeMeta.avg_audio_score)}</strong></span>
                )}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/60">
              {originalUrl && !mediaError ? (
                <audio ref={audioRef} src={originalUrl} controls onError={() => setMediaError(true)} className="w-full" />
              ) : (
                <p className="py-2 text-center text-xs text-slate-500">Audio file is unavailable for this saved analysis.</p>
              )}
            </div>

            {/* Waveform & Spectrogram Tabs */}
            {(evMap.audio_waveform || evMap.audio_spectrogram) && (
              <div className="mt-4 space-y-3">
                <div className="inline-flex gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-slate-900">
                  {evMap.audio_waveform && (
                    <button
                      onClick={() => setAudioVisualTab('waveform')}
                      className={`rounded-md px-3 py-1 text-xs font-medium ${audioVisualTab === 'waveform' ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-100' : 'text-slate-500 hover:text-slate-900 dark:text-slate-400'}`}
                    >
                      Waveform
                    </button>
                  )}
                  {evMap.audio_spectrogram && (
                    <button
                      onClick={() => setAudioVisualTab('spectrogram')}
                      className={`rounded-md px-3 py-1 text-xs font-medium ${audioVisualTab === 'spectrogram' ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-100' : 'text-slate-500 hover:text-slate-900 dark:text-slate-400'}`}
                    >
                      Spectrogram
                    </button>
                  )}
                </div>

                {audioVisualTab === 'waveform' && evMap.audio_waveform && (
                  <div className="space-y-1.5">
                    <div className="overflow-hidden rounded-lg border border-slate-200 bg-[#0F172A] dark:border-slate-800">
                      <img src={resolveApiUrl(evMap.audio_waveform.visualization_url)} alt="Audio Waveform" className="w-full object-contain" />
                    </div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">{evMap.audio_waveform.explanation}</p>
                  </div>
                )}

                {audioVisualTab === 'spectrogram' && evMap.audio_spectrogram && (
                  <div className="space-y-1.5">
                    <div className="overflow-hidden rounded-lg border border-slate-200 bg-[#0F172A] dark:border-slate-800">
                      <img src={resolveApiUrl(evMap.audio_spectrogram.visualization_url)} alt="STFT Spectrogram" className="w-full object-contain" />
                    </div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">{evMap.audio_spectrogram.explanation}</p>
                  </div>
                )}
              </div>
            )}

            {/* Audio Segment Timeline & Donut Breakdown */}
            {safeVideoSegments.length > 0 && (
              <div className="mt-4">
                <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-500">
                  <span>00:00</span>
                  <span>Click any segment to seek audio</span>
                  <span>{formatTimestamp(totalDuration)}</span>
                </div>
                <div className="flex h-7 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800">
                  {safeVideoSegments.map((seg) => {
                    const widthPct = totalDuration > 0 ? ((seg.end_time_s - seg.start_time_s) / totalDuration) * 100 : 100 / Math.max(1, safeVideoSegments.length);
                    return (
                      <button
                        key={seg.id}
                        onClick={() => seekTo(seg)}
                        title={`${formatTimestamp(seg.start_time_s)}–${formatTimestamp(seg.end_time_s)} · ${TIMELINE_LABELS[seg.category] || seg.category}`}
                        className={`h-full transition-opacity hover:opacity-85 ${activeSegId === seg.id ? 'ring-2 ring-inset ring-white' : ''}`}
                        style={{ width: `${Math.max(1.5, widthPct)}%`, backgroundColor: TIMELINE_COLORS[seg.category] || '#94A3B8' }}
                      />
                    );
                  })}
                </div>
              </div>
            )}

            {durationBreakdown.length > 0 && (
              <div className="mt-4">
                <VideoDurationDonut
                  buckets={durationBreakdown.map((b) => ({
                    ...b,
                    label:
                      b.key === 'ai_generated'
                        ? 'Potential synthetic speech'
                        : b.key === 'no_anomaly'
                        ? 'No strong speech anomaly'
                        : b.label,
                  }))}
                  totalDurationS={totalDuration}
                  onSelectBucket={(b) => {
                    if (b.firstSegment) seekTo(b.firstSegment);
                  }}
                />
              </div>
            )}
          </div>

          {safeVideoSegments.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
              <h3 className="mb-3 text-sm font-semibold text-slate-900 dark:text-slate-100">Speech Segment Intervals (4s windows)</h3>
              <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Timestamp</th>
                      <th className="px-3 py-2">Category</th>
                      <th className="px-3 py-2">Synthetic Score</th>
                      <th className="px-3 py-2">Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {safeVideoSegments.map((seg) => {
                      const sm = verdictMeta(seg.category);
                      return (
                        <tr
                          key={seg.id}
                          onClick={() => seekTo(seg)}
                          className={`cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/50 ${activeSegId === seg.id ? 'bg-indigo-50/50 dark:bg-indigo-950/20' : ''}`}
                        >
                          <td className="px-3 py-2 font-mono font-medium text-[#4F46E5] dark:text-indigo-400">
                            {formatTimestamp(seg.start_time_s)} – {formatTimestamp(seg.end_time_s)}
                          </td>
                          <td className="px-3 py-2">
                            <span className={`inline-flex rounded border px-1.5 py-0.5 text-[10px] font-medium ${sm.badgeClass}`}>{sm.shortLabel}</span>
                          </td>
                          <td className="px-3 py-2 font-medium tabular-nums text-slate-900 dark:text-slate-100">{formatPercent(seg.max_score)}</td>
                          <td className="px-3 py-2 text-slate-500 dark:text-slate-400">{seg.notes || '—'}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {/* VIDEO FORENSICS WORKSPACE */}
      {data.media_type === 'video' && data.status === 'completed' && (
        <section className="space-y-5">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Video Player &amp; Timeline</h3>
              <div className="flex flex-wrap gap-3 text-xs text-slate-500 dark:text-slate-400">
                <span>Duration: <strong className="text-slate-800 dark:text-slate-200">{totalDuration.toFixed(1)}s</strong></span>
                <span>Analyzed: <strong className="text-slate-800 dark:text-slate-200">{analyzedFrames} frames</strong></span>
                {flaggedFrames !== null && (
                  <span>Flagged: <strong className="text-slate-800 dark:text-slate-200">{flaggedFrames}/{analyzedFrames}</strong></span>
                )}
                {sceneCount !== null && (
                  <span>Scenes: <strong className="text-slate-800 dark:text-slate-200">{sceneCount}</strong></span>
                )}
                <span>Rate: <strong className="text-slate-800 dark:text-slate-200">{sampleFps} fps</strong></span>
                <span>Est. flagged: <strong className="text-slate-800 dark:text-slate-200">{suspDuration.toFixed(1)}s</strong></span>
                {inconclusiveDur !== null && inconclusiveDur > 0 && (
                  <span>Inconclusive: <strong className="text-slate-800 dark:text-slate-200">{inconclusiveDur.toFixed(1)}s</strong></span>
                )}
                {avgAiScore !== null && (
                  <span>Avg AI score: <strong className="text-slate-800 dark:text-slate-200">{formatPercent(avgAiScore)}</strong></span>
                )}
              </div>
            </div>

            <div className="overflow-hidden rounded-lg border border-slate-200 bg-black dark:border-slate-800">
              {originalUrl && !mediaError ? (
                <video
                  ref={videoRef}
                  src={originalUrl}
                  controls
                  onError={() => setMediaError(true)}
                  className="max-h-[420px] w-full"
                />
              ) : (
                <div className="flex h-48 items-center justify-center px-4 text-center text-xs text-slate-400">
                  Uploaded video file is unavailable for this saved analysis. Saved timestamps and report data remain intact below.
                </div>
              )}
            </div>

            {/* Colour-coded Timeline */}
            <div className="mt-4">
              <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-500">
                <span>00:00</span>
                <span>Click any interval to seek video</span>
                <span>{formatTimestamp(totalDuration)}</span>
              </div>
              {safeVideoSegments.length > 0 ? (
                <div className="flex h-7 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800">
                  {safeVideoSegments.map((seg) => {
                    const widthPct =
                      totalDuration > 0
                        ? ((seg.end_time_s - seg.start_time_s) / totalDuration) * 100
                        : 100 / Math.max(1, safeVideoSegments.length);
                    const active = activeSegId === seg.id;
                    return (
                      <button
                        key={seg.id}
                        onClick={() => seekTo(seg)}
                        title={`${formatTimestamp(seg.start_time_s)}–${formatTimestamp(seg.end_time_s)} · ${TIMELINE_LABELS[seg.category] || seg.category}`}
                        className={`h-full transition-opacity hover:opacity-85 ${active ? 'ring-2 ring-inset ring-white' : ''}`}
                        style={{
                          width: `${Math.max(1.5, widthPct)}%`,
                          backgroundColor: TIMELINE_COLORS[seg.category] || '#94A3B8',
                        }}
                      />
                    );
                  })}
                </div>
              ) : (
                <div className="rounded-md border border-dashed border-slate-300 bg-slate-50 px-3 py-3 text-center text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-900/50 dark:text-slate-400">
                  Timeline interval data is not available for this analysis version.
                </div>
              )}

              <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-600 dark:text-slate-400">
                {Object.entries(TIMELINE_COLORS).map(([k, color]) => (
                  <span key={k} className="inline-flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: color }} />
                    {TIMELINE_LABELS[k]}
                  </span>
                ))}
              </div>
            </div>

            {durationBreakdown.length > 0 ? (
              <div className="mt-4">
                <VideoDurationDonut
                  buckets={durationBreakdown}
                  totalDurationS={totalDuration}
                  onSelectBucket={(b) => {
                    if (b.firstSegment) seekTo(b.firstSegment);
                  }}
                />
              </div>
            ) : (
              <div className="mt-4 rounded-lg border border-dashed border-slate-300 bg-[#F8FAFC] px-4 py-3 text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-900/50 dark:text-slate-400">
                Estimated video content breakdown: Not available for this analysis version.
              </div>
            )}
          </div>

          {/* Embedded Audio (AudioDNA) & SyncDNA card for Video analyses */}
          {embeddedAudio && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <AudioLines className="h-4 w-4 text-[#4F46E5]" />
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Embedded Audio Analysis (AudioDNA)
                  </h3>
                </div>
                <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-medium capitalize text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                  {embeddedAudio.status === 'no_audio_track'
                    ? 'Audio Track: Not Present · Not Applicable'
                    : String(embeddedAudio.status ?? 'unknown').replace(/_/g, ' ')}
                </span>
              </div>

              {embeddedAudio.status === 'no_audio_track' ? (
                <div className="mb-2 grid gap-2 text-xs sm:grid-cols-2">
                  <div className="rounded-md border border-slate-200 bg-[#F8FAFC] px-3 py-2 dark:border-slate-800 dark:bg-slate-900/50">
                    <span className="text-slate-500">Audio Track:</span>{' '}
                    <strong className="text-slate-800 dark:text-slate-200">Not Present</strong>
                  </div>
                  <div className="rounded-md border border-slate-200 bg-[#F8FAFC] px-3 py-2 dark:border-slate-800 dark:bg-slate-900/50">
                    <span className="text-slate-500">Audio Analysis:</span>{' '}
                    <strong className="text-slate-800 dark:text-slate-200">Not Applicable</strong>
                  </div>
                </div>
              ) : null}

              {/* Combined Findings Summary (independent modalities — never averaged!) */}
              <div className="mb-3 rounded-lg border border-slate-200 bg-[#F8FAFC] px-3 py-2 text-xs dark:border-slate-800 dark:bg-slate-900/50">
                <div>
                  <span className="text-slate-500">Visual assessment:</span>{' '}
                  <strong className="text-slate-800 dark:text-slate-200">{verdictMeta(data.summary_verdict).label}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Audio assessment:</span>{' '}
                  <strong className="text-slate-800 dark:text-slate-200">
                    {embeddedAudio.status === 'no_audio_track'
                      ? 'Not Applicable (no audio track)'
                      : embeddedAudio.status === 'completed'
                      ? verdictMeta(String(embeddedAudio.prediction ?? 'inconclusive')).label
                      : String(embeddedAudio.status ?? 'unavailable').replace(/_/g, ' ')}
                  </strong>
                </div>
                <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  Visual and audio assessments are reported independently — unrelated detector scores are never averaged into a single overall fake percentage.
                </div>
              </div>

              <p className="text-xs text-slate-500 dark:text-slate-400">
                {embeddedAudio.stream_id ? (
                  <>Default stream <code className="font-mono text-[11px]">{String(embeddedAudio.stream_id)}</code> ({String(embeddedAudio.stream_info ?? '')}). </>
                ) : null}
                {typeof embeddedAudio.avg_audio_score === 'number' ? (
                  <>Mean synthetic speech score: <strong className="text-slate-800 dark:text-slate-200">{formatPercent(embeddedAudio.avg_audio_score)}</strong> (independent of visual score). </>
                ) : null}
                {embeddedAudio.reason ? String(embeddedAudio.reason) : null}
              </p>

              {/* Aligned Audio Timeline seeking the main video player */}
              {embeddedAudioSegs.length > 0 && (
                <div className="mt-3">
                  <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500">
                    <span>00:00 (Audio track)</span>
                    <span>Click any audio segment to seek video</span>
                    <span>{formatTimestamp(embeddedAudioDur)}</span>
                  </div>
                  <div className="flex h-6 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800">
                    {embeddedAudioSegs.map((seg) => {
                      const wPct = embeddedAudioDur > 0 ? ((seg.end_time_s - seg.start_time_s) / embeddedAudioDur) * 100 : 100;
                      return (
                        <button
                          key={seg.id}
                          onClick={() => seekTo(seg)}
                          title={`Audio ${formatTimestamp(seg.start_time_s)}–${formatTimestamp(seg.end_time_s)} · ${seg.notes || seg.category}`}
                          className="h-full transition-opacity hover:opacity-85"
                          style={{
                            width: `${Math.max(1.5, wPct)}%`,
                            backgroundColor: TIMELINE_COLORS[seg.category] || '#94A3B8',
                          }}
                        />
                      );
                    })}
                  </div>
                </div>
              )}

              {embeddedAudioBreakdown.length > 0 && (
                <div className="mt-3">
                  <VideoDurationDonut
                    buckets={embeddedAudioBreakdown.map((b) => ({
                      ...b,
                      label:
                        b.key === 'ai_generated'
                          ? 'Potential synthetic speech'
                          : b.key === 'no_anomaly'
                          ? 'No strong speech anomaly'
                          : b.label,
                    }))}
                    totalDurationS={embeddedAudioDur}
                    onSelectBucket={(b) => {
                      if (b.firstSegment) seekTo(b.firstSegment);
                    }}
                  />
                </div>
              )}

              {(evMap.audio_waveform || evMap.audio_spectrogram) && (
                <div className="mt-3 grid gap-3 md:grid-cols-2">
                  {evMap.audio_waveform && (
                    <figure className="space-y-1">
                      <img src={resolveApiUrl(evMap.audio_waveform.visualization_url)} alt="Embedded Audio Waveform" className="w-full rounded-lg border border-slate-200 bg-[#0F172A] dark:border-slate-800" />
                      <figcaption className="text-center text-[11px] text-slate-500">Extracted Audio Waveform</figcaption>
                    </figure>
                  )}
                  {evMap.audio_spectrogram && (
                    <figure className="space-y-1">
                      <img src={resolveApiUrl(evMap.audio_spectrogram.visualization_url)} alt="Embedded Audio Spectrogram" className="w-full rounded-lg border border-slate-200 bg-[#0F172A] dark:border-slate-800" />
                      <figcaption className="text-center text-[11px] text-slate-500">Extracted Audio Spectrogram</figcaption>
                    </figure>
                  )}
                </div>
              )}

              {syncDna && (
                <div className="mt-3 rounded-lg border border-amber-200/70 bg-amber-50/40 px-3 py-2 text-[11px] text-amber-900/90 dark:border-amber-900/50 dark:bg-amber-950/20 dark:text-amber-200/90">
                  <strong>SyncDNA (Audio-Visual Consistency):</strong> {String(syncDna.status ?? 'unavailable').toUpperCase()} — {String(syncDna.reason ?? '')}
                </div>
              )}
            </div>
          )}

          {/* Clickable intervals table */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
            <div className="mb-3 flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Detected Intervals (Approximate)</h3>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400">
                <input
                  type="checkbox"
                  checked={showSegHeatmap}
                  onChange={(e) => setShowSegHeatmap(e.target.checked)}
                  className="rounded border-slate-300 text-[#4F46E5] focus:ring-[#4F46E5]"
                />
                Show frame heatmaps
              </label>
            </div>

            <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Timestamp</th>
                    <th className="px-3 py-2">Category</th>
                    <th className="px-3 py-2">Frames</th>
                    <th className="px-3 py-2">Avg AI Score</th>
                    <th className="px-3 py-2">Avg Face Score</th>
                    <th className="px-3 py-2">Peak Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {safeVideoSegments.length > 0 ? (
                    safeVideoSegments.map((seg) => {
                      const sm = verdictMeta(seg.category);
                      return (
                        <tr
                          key={seg.id}
                          className={`cursor-pointer transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/50 ${
                            activeSegId === seg.id ? 'bg-indigo-50/50 dark:bg-indigo-950/20' : ''
                          }`}
                          onClick={() => seekTo(seg)}
                        >
                          <td className="px-3 py-2 font-mono font-medium text-[#4F46E5] dark:text-indigo-400">
                            {formatTimestamp(seg.start_time_s)} – {formatTimestamp(seg.end_time_s)}
                          </td>
                          <td className="px-3 py-2">
                            <span className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium ${sm.badgeClass}`}>
                              {sm.shortLabel}
                            </span>
                          </td>
                          <td className="px-3 py-2 text-slate-600 dark:text-slate-300">{seg.frame_count}</td>
                          <td className="px-3 py-2 tabular-nums text-slate-600 dark:text-slate-300">{formatPercent(seg.avg_ai_score)}</td>
                          <td className="px-3 py-2 tabular-nums text-slate-600 dark:text-slate-300">{formatPercent(seg.avg_deepfake_score)}</td>
                          <td className="px-3 py-2 font-medium tabular-nums text-slate-900 dark:text-slate-100">{formatPercent(seg.max_score)}</td>
                        </tr>
                      );
                    })
                  ) : (
                    <tr>
                      <td colSpan={6} className="px-3 py-4 text-center text-slate-500 dark:text-slate-400">
                        Interval details are not available for this analysis version.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>

            {suspiciousSegments.length > 0 && (
              <div className="mt-4">
                <h4 className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-300">Representative Flagged Frames</h4>
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {suspiciousSegments.map((seg) => {
                    const imgUrl = showSegHeatmap && seg.representative_heatmap_url
                      ? resolveApiUrl(seg.representative_heatmap_url)
                      : resolveApiUrl(seg.representative_frame_url);
                    const sm = verdictMeta(seg.category);
                    return (
                      <button
                        key={seg.id}
                        onClick={() => seekTo(seg)}
                        className="overflow-hidden rounded-lg border border-slate-200 bg-[#F8FAFC] text-left transition-colors hover:border-[#4F46E5] dark:border-slate-800 dark:bg-slate-900/60"
                      >
                        <div className="aspect-video w-full bg-slate-900">
                          {imgUrl && <img src={imgUrl} alt={`Frame at ${seg.representative_timestamp_s}s`} className="h-full w-full object-cover" />}
                        </div>
                        <div className="flex items-center justify-between gap-2 p-2.5">
                          <span className="font-mono text-xs font-medium text-[#4F46E5] dark:text-indigo-400">
                            t={formatTimestamp(seg.representative_timestamp_s ?? seg.start_time_s)}
                          </span>
                          <span className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${sm.badgeClass}`}>
                            {sm.shortLabel} · {formatPercent(seg.max_score, 0)}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* Trust Passport (File Integrity & Technical Provenance) */}
      {data.status === 'completed' && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="mb-2.5 text-sm font-semibold text-slate-900 dark:text-slate-100">
            Trust Passport — File Integrity &amp; Provenance
          </h3>
          <dl className="grid gap-2 text-xs sm:grid-cols-2">
            <div>
              <dt className="text-[11px] text-slate-400">Analysis ID</dt>
              <dd className="break-all font-mono text-[11px] text-slate-800 dark:text-slate-200">{data.id}</dd>
            </div>
            <div>
              <dt className="text-[11px] text-slate-400">Revision / Media Type</dt>
              <dd className="text-slate-800 dark:text-slate-200">
                Rev {data.revision_number ?? 1} · {data.media_type.toUpperCase()} · {formatBytes(data.file_size_bytes)}
              </dd>
            </div>
            {typeof safeMeta.sha256 === 'string' && (
              <div className="sm:col-span-2">
                <dt className="text-[11px] text-slate-400">SHA-256 File Fingerprint</dt>
                <dd className="break-all font-mono text-[11px] text-slate-800 dark:text-slate-200">{safeMeta.sha256}</dd>
              </div>
            )}
          </dl>
          <p className="mt-2 text-[11px] text-slate-400">
            File integrity verifies the exact bytes analyzed; it does not by itself prove content authenticity.
          </p>
        </section>
      )}

      {/* Grounded Evidence Explanation */}
      {data.status === 'completed' && data.explanation_json && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3 flex items-center gap-2">
            <Info className="h-4 w-4 text-[#4F46E5]" />
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Evidence-Based Explanation</h3>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">What Was Detected</h4>
              <ul className="space-y-1.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {(data.explanation_json.what ?? []).map((line, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-[#4F46E5]" />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </div>
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">Supporting Evidence</h4>
              <ul className="space-y-1.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {(data.explanation_json.why ?? []).map((line, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-slate-400" />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-amber-200/80 bg-amber-50/50 p-3 dark:border-amber-900/50 dark:bg-amber-950/20">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-amber-800 dark:text-amber-300">
              Limitations &amp; Uncertainty
            </h4>
            <ul className="mt-1.5 space-y-1 text-xs leading-relaxed text-amber-900/90 dark:text-amber-200/90">
              {(data.explanation_json.limitations ?? []).map((lim, i) => (
                <li key={i}>• {lim}</li>
              ))}
            </ul>
            {data.explanation_json.confidence_note && (
              <p className="mt-2 text-[11px] text-amber-800/80 dark:text-amber-300/80">
                {data.explanation_json.confidence_note}
              </p>
            )}
          </div>
        </section>
      )}

      {/* Version History & Before/After Comparison */}
      {revisions && revisions.revisions.length > 1 && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3 flex items-center gap-2">
            <History className="h-4 w-4 text-[#4F46E5]" />
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Analysis Version History ({revisions.revisions.length} revisions)
            </h3>
          </div>

          {revisions.comparison && (
            <div className="mb-4 grid gap-3 rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 text-xs sm:grid-cols-2 dark:border-slate-800 dark:bg-slate-900/50">
              <div>
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Previous — Rev {revisions.comparison.previous_revision}
                </div>
                <div className="mt-0.5 font-medium text-slate-800 dark:text-slate-200">
                  {verdictMeta(revisions.comparison.previous_verdict).label}
                </div>
                <div className="text-[11px] text-slate-500">
                  {revisions.comparison.previous_model || '—'} ({revisions.comparison.previous_version || '—'}) ·{' '}
                  {formatPercent(revisions.comparison.previous_score)}
                </div>
              </div>
              <div>
                <div className="text-[10px] font-semibold uppercase tracking-wider text-[#4F46E5] dark:text-indigo-400">
                  Latest — Rev {revisions.comparison.latest_revision}
                </div>
                <div className="mt-0.5 font-medium text-slate-800 dark:text-slate-200">
                  {verdictMeta(revisions.comparison.latest_verdict).label}
                </div>
                <div className="text-[11px] text-slate-500">
                  {revisions.comparison.latest_model || '—'} ({revisions.comparison.latest_version || '—'}) ·{' '}
                  {formatPercent(revisions.comparison.latest_score)}
                </div>
              </div>
              <p className="text-[11px] text-slate-500 sm:col-span-2 dark:text-slate-400">
                {revisions.comparison.note}
              </p>
            </div>
          )}

          <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                <tr>
                  <th className="px-3 py-1.5">Revision</th>
                  <th className="px-3 py-1.5">Title</th>
                  <th className="px-3 py-1.5">Model / Version</th>
                  <th className="px-3 py-1.5">Finding</th>
                  <th className="px-3 py-1.5">Peak Score</th>
                  <th className="px-3 py-1.5">Date</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {revisions.revisions.map((rev) => {
                  const isCurrent = rev.id === data.id;
                  const rm = verdictMeta(rev.summary_verdict);
                  return (
                    <tr key={rev.id} className={isCurrent ? 'bg-indigo-50/50 dark:bg-indigo-950/20' : ''}>
                      <td className="px-3 py-2 font-mono font-semibold text-slate-700 dark:text-slate-200">
                        Rev {rev.revision_number}
                      </td>
                      <td className="px-3 py-2">
                        {isCurrent ? (
                          <span className="font-medium text-slate-900 dark:text-slate-100">{rev.title} (current)</span>
                        ) : (
                          <Link to={`/analysis/${rev.id}`} className="font-medium text-[#4F46E5] hover:underline dark:text-indigo-400">
                            {rev.title}
                          </Link>
                        )}
                      </td>
                      <td className="px-3 py-2 text-slate-600 dark:text-slate-300">
                        {rev.model_name || '—'} {rev.model_version ? `(${rev.model_version})` : ''}
                      </td>
                      <td className="px-3 py-2">
                        <span className={`inline-flex rounded border px-1.5 py-0.5 text-[10px] font-medium ${rm.badgeClass}`}>
                          {rm.shortLabel}
                        </span>
                      </td>
                      <td className="px-3 py-2 tabular-nums text-slate-700 dark:text-slate-300">
                        {formatPercent(rev.summary_confidence)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-500">
                        {formatRelativeDate(rev.created_at)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <ConfirmDialog
        open={confirmOpen}
        title="Delete analysis session?"
        description={`This will permanently remove "${data.title}" and all saved visualizations.`}
        confirmLabel="Delete permanently"
        onConfirm={confirmDelete}
        onCancel={() => setConfirmOpen(false)}
        busy={deleting}
      />

      <DuplicateNameModal
        key={dupModal.attempted + data.id}
        open={dupModal.open}
        message={dupModal.message}
        attemptedTitle={dupModal.attempted}
        suggestions={dupModal.suggestions}
        busy={dupBusy}
        onCancel={() => setDupModal((d) => ({ ...d, open: false }))}
        onSelect={async (newTitle) => {
          setDupBusy(true);
          try {
            await commitRename(newTitle);
          } finally {
            setDupBusy(false);
          }
        }}
      />
    </div>
  );
}
