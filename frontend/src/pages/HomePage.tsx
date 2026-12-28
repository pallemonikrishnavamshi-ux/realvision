import React, { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  AudioLines,
  Film,
  Image as ImageIcon,
  Loader2,
  ShieldCheck,
  Upload,
  X,
} from 'lucide-react';
import { api, DuplicateTitleApiError } from '../services/api';
import { AnalysisDetail, AnalysisMode, HealthPayload, MediaType } from '../types';
import { formatBytes } from '../utils/format';
import { DuplicateNameModal } from '../components/DuplicateNameModal';

interface HomePageProps {
  health: HealthPayload | null;
  onAnalysisCreated: (detail: AnalysisDetail) => void;
  onHistoryRefresh: () => Promise<void>;
}

const IMAGE_ACCEPT = '.jpg,.jpeg,.png,.webp,.bmp';
const VIDEO_ACCEPT = '.mp4,.mov,.avi,.mkv,.webm';
const AUDIO_ACCEPT = '.wav,.mp3,.flac,.m4a,.ogg';

export function HomePage({ health, onAnalysisCreated, onHistoryRefresh }: HomePageProps) {
  const [mode, setMode] = useState<MediaType>('image');
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>('standard');
  const [file, setFile] = useState<File | null>(null);
  const [customTitle, setCustomTitle] = useState('');
  const [dupModal, setDupModal] = useState<{
    open: boolean;
    message: string;
    attempted: string;
    suggestions: string[];
  }>({ open: false, message: '', attempted: '', suggestions: [] });
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [meta, setMeta] = useState<{ dims?: string; duration?: number }>({});
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState('');

  const inputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const pollRef = useRef<number | null>(null);
  const navigate = useNavigate();

  const maxImgMb = health?.limits.max_image_size_mb ?? 10;
  const maxVidMb = health?.limits.max_video_size_mb ?? 25;
  const maxVidSec = health?.limits.max_video_duration_seconds ?? 60;
  const sampleFps = health?.limits.video_sample_fps ?? 1;
  const audioEnabled = Boolean(health?.limits.audio_enabled);
  const maxAudMb = health?.limits.max_audio_size_mb ?? 15;
  const maxAudSec = health?.limits.max_audio_duration_seconds ?? 120;

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (pollRef.current) window.clearInterval(pollRef.current);
      abortRef.current?.abort();
    };
  }, [previewUrl]);

  const clearSelection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setCustomTitle('');
    setPreviewUrl(null);
    setMeta({});
    setError(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const switchMode = (next: MediaType) => {
    if (submitting) return;
    setMode(next);
    clearSelection();
  };

  const validateAndSelect = (selected: File) => {
    setError(null);
    const ext = `.${(selected.name.split('.').pop() || '').toLowerCase()}`;
    if (mode === 'image') {
      const allowed = IMAGE_ACCEPT.split(',');
      if (!allowed.includes(ext)) {
        setError(`Unsupported image format (${ext || 'unknown'}). Use JPG, PNG, WebP, or BMP.`);
        return;
      }
      if (selected.size > maxImgMb * 1024 * 1024) {
        setError(`Image exceeds the ${maxImgMb} MB limit (${formatBytes(selected.size)}).`);
        return;
      }
    } else if (mode === 'video') {
      const allowed = VIDEO_ACCEPT.split(',');
      if (!allowed.includes(ext)) {
        setError(`Unsupported video format (${ext || 'unknown'}). Use MP4, MOV, AVI, MKV, or WebM.`);
        return;
      }
      if (selected.size > maxVidMb * 1024 * 1024) {
        setError(`Video exceeds the ${maxVidMb} MB limit (${formatBytes(selected.size)}).`);
        return;
      }
    } else {
      const allowed = AUDIO_ACCEPT.split(',');
      if (!allowed.includes(ext)) {
        setError(`Unsupported audio format (${ext || 'unknown'}). Use WAV, MP3, FLAC, M4A, or OGG.`);
        return;
      }
      if (selected.size > maxAudMb * 1024 * 1024) {
        setError(`Audio exceeds the ${maxAudMb} MB limit (${formatBytes(selected.size)}).`);
        return;
      }
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(selected);
    setFile(selected);
    setPreviewUrl(url);
    setMeta({});

    if (mode === 'image') {
      const img = new Image();
      img.onload = () => setMeta({ dims: `${img.naturalWidth} × ${img.naturalHeight} px` });
      img.src = url;
    } else if (mode === 'video') {
      const vid = document.createElement('video');
      vid.preload = 'metadata';
      vid.onloadedmetadata = () => {
        setMeta({
          dims: vid.videoWidth ? `${vid.videoWidth} × ${vid.videoHeight} px` : undefined,
          duration: vid.duration,
        });
        if (vid.duration > maxVidSec) {
          setError(`Video duration (${vid.duration.toFixed(1)}s) exceeds the ${maxVidSec}s limit.`);
        }
      };
      vid.src = url;
    } else {
      const aud = document.createElement('audio');
      aud.preload = 'metadata';
      aud.onloadedmetadata = () => {
        setMeta({ duration: aud.duration });
        if (aud.duration > maxAudSec) {
          setError(`Audio duration (${aud.duration.toFixed(1)}s) exceeds the ${maxAudSec}s limit.`);
        }
      };
      aud.src = url;
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (submitting) return;
    const f = e.dataTransfer.files?.[0];
    if (f) validateAndSelect(f);
  };

  const cancelAnalysis = () => {
    abortRef.current?.abort();
    if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setSubmitting(false);
    setProgress(0);
    setStage('');
  };

  const runAnalysis = async (titleOverride?: string) => {
    if (!file) return;
    if (mode === 'video' && meta.duration && meta.duration > maxVidSec) {
      setError(`Video duration (${meta.duration.toFixed(1)}s) exceeds the ${maxVidSec}s maximum.`);
      return;
    }
    if (mode === 'audio' && meta.duration && meta.duration > maxAudSec) {
      setError(`Audio duration (${meta.duration.toFixed(1)}s) exceeds the ${maxAudSec}s maximum.`);
      return;
    }

    const titleToUse = (titleOverride ?? customTitle).trim() || undefined;
    setError(null);
    setSubmitting(true);
    setProgress(mode === 'image' ? 25 : mode === 'audio' ? 25 : 8);
    setStage(
      mode === 'image'
        ? 'Uploading image & running neural detectors + forensic algorithms…'
        : mode === 'audio'
        ? 'Decoding audio, generating waveform/spectrogram & running XLS-R detector…'
        : 'Uploading video & validating stream…'
    );

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      if (mode === 'image') {
        const result = await api.analyzeImage(file, controller.signal, titleToUse, analysisMode);
        setProgress(100);
        setStage('Completed');
        onAnalysisCreated(result);
        await onHistoryRefresh();
        navigate(`/analysis/${result.id}`);
      } else if (mode === 'audio') {
        const result = await api.analyzeAudio(file, controller.signal, titleToUse, analysisMode);
        setProgress(100);
        setStage('Completed');
        onAnalysisCreated(result);
        await onHistoryRefresh();
        navigate(`/analysis/${result.id}`);
      } else {
        const job = await api.analyzeVideo(file, controller.signal, titleToUse, true, analysisMode);
        setProgress(job.progress || 10);
        setStage(job.stage || 'Queued for frame extraction…');
        await onHistoryRefresh();

        pollRef.current = window.setInterval(async () => {
          try {
            const st = await api.getJob(job.job_id);
            setProgress(st.progress);
            setStage(st.stage || 'Processing sampled frames…');
            if (st.status === 'completed' && st.analysis) {
              if (pollRef.current) window.clearInterval(pollRef.current);
              pollRef.current = null;
              setSubmitting(false);
              onAnalysisCreated(st.analysis);
              await onHistoryRefresh();
              navigate(`/analysis/${st.analysis.id}`);
            } else if (st.status === 'failed') {
              if (pollRef.current) window.clearInterval(pollRef.current);
              pollRef.current = null;
              setSubmitting(false);
              setError(st.error_message || 'Video analysis failed.');
              await onHistoryRefresh();
            }
          } catch (err) {
            if (pollRef.current) window.clearInterval(pollRef.current);
            pollRef.current = null;
            setSubmitting(false);
            setError(err instanceof Error ? err.message : 'Lost connection while polling video job.');
          }
        }, 1200);
      }
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') return;
      setSubmitting(false);
      setProgress(0);
      setStage('');
      if (err instanceof DuplicateTitleApiError) {
        setDupModal({
          open: true,
          message: err.message,
          attempted: titleToUse || customTitle || file.name,
          suggestions: err.suggestions,
        });
        return;
      }
      setError(err instanceof Error ? err.message : 'Analysis request failed.');
    }
  };

  return (
    <div className="mx-auto flex min-h-[calc(100vh-3.5rem)] max-w-2xl flex-col items-center justify-center px-4 py-12">
      <div className="mb-7 text-center">
        <h2 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl dark:text-slate-100">
          What would you like to verify?
        </h2>
        <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
          Discover the evidence behind your images, videos{audioEnabled ? ', and audio' : ''}.
        </p>
      </div>

      <div className="w-full rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        {/* Mode Switch */}
        <div className={`mb-4 grid rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-slate-900 ${audioEnabled ? 'grid-cols-3' : 'grid-cols-2'}`}>
          <button
            type="button"
            onClick={() => switchMode('image')}
            disabled={submitting}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-[13px] font-medium transition-colors ${
              mode === 'image'
                ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-100'
                : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            <ImageIcon className="h-4 w-4" />
            Image Analysis
          </button>
          <button
            type="button"
            onClick={() => switchMode('video')}
            disabled={submitting}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-[13px] font-medium transition-colors ${
              mode === 'video'
                ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-100'
                : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            <Film className="h-4 w-4" />
            Video Analysis
          </button>
          {audioEnabled && (
            <button
              type="button"
              onClick={() => switchMode('audio')}
              disabled={submitting}
              className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-[13px] font-medium transition-colors ${
                mode === 'audio'
                  ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-slate-100'
                  : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              <AudioLines className="h-4 w-4" />
              Audio Analysis
            </button>
          )}
        </div>

        {/* Dropzone / Preview */}
        {!file ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-6 py-12 text-center transition-colors ${
              dragActive
                ? 'border-[#4F46E5] bg-indigo-50/50 dark:bg-indigo-950/20'
                : 'border-slate-300 bg-[#F8FAFC] hover:border-slate-400 dark:border-slate-700 dark:bg-slate-900/50 dark:hover:border-slate-600'
            }`}
          >
            <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
              <Upload className="h-5 w-5" />
            </div>
            <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
              Drag &amp; drop your {mode} here, or <span className="text-[#4F46E5]">browse files</span>
            </p>
            <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">
              {mode === 'image'
                ? `JPG, PNG, WebP, or BMP · Up to ${maxImgMb} MB`
                : mode === 'audio'
                ? `WAV, MP3, FLAC, M4A, or OGG · Up to ${maxAudMb} MB · Max ${maxAudSec}s (4s segments, XLS-R 53)`
                : `MP4, MOV, AVI, MKV, or WebM · Up to ${maxVidMb} MB · Max ${maxVidSec}s (${sampleFps} fps sampling)`}
            </p>
            <input
              ref={inputRef}
              type="file"
              accept={mode === 'image' ? IMAGE_ACCEPT : mode === 'audio' ? AUDIO_ACCEPT : VIDEO_ACCEPT}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) validateAndSelect(f);
              }}
            />
          </div>
        ) : (
          <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 dark:border-slate-700 dark:bg-slate-900/60">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
              <div className={`relative w-full shrink-0 overflow-hidden rounded-md border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-800 ${mode === 'audio' ? 'flex items-center justify-center p-2 sm:w-56' : 'h-28 sm:w-40'}`}>
                {mode === 'image' && previewUrl ? (
                  <img src={previewUrl} alt="Selected preview" className="h-full w-full object-cover" />
                ) : mode === 'audio' && previewUrl ? (
                  <audio src={previewUrl} controls className="w-full" />
                ) : previewUrl ? (
                  <video src={previewUrl} className="h-full w-full object-cover" muted controls />
                ) : null}
              </div>

              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-start justify-between gap-2">
                  <p className="truncate text-sm font-medium text-slate-900 dark:text-slate-100">{file.name}</p>
                  {!submitting && (
                    <button
                      onClick={clearSelection}
                      className="rounded p-1 text-slate-400 hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-700 dark:hover:text-slate-200"
                      aria-label="Remove file"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  )}
                </div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-500 dark:text-slate-400">
                  <span>{formatBytes(file.size)}</span>
                  {meta.dims && <span>{meta.dims}</span>}
                  {meta.duration !== undefined && <span>{meta.duration.toFixed(1)}s duration</span>}
                </div>
                {mode === 'video' && (
                  <p className="pt-1 text-[11px] text-slate-500 dark:text-slate-400">
                    Samples ~{Math.max(1, Math.ceil((meta.duration || 0) * sampleFps))} frame(s) at {sampleFps} fps on CPU.
                    {audioEnabled ? ' Embedded audio is inspected and analyzed automatically via AudioDNA if present.' : ''}
                  </p>
                )}
                <div className="pt-2">
                  <label htmlFor="custom-analysis-title" className="mb-1 block text-[11px] font-medium text-slate-600 dark:text-slate-400">
                    Analysis Name <span className="font-normal text-slate-400">(optional — auto-numbered if blank)</span>
                  </label>
                  <input
                    id="custom-analysis-title"
                    type="text"
                    maxLength={200}
                    disabled={submitting}
                    value={customTitle}
                    onChange={(e) => setCustomTitle(e.target.value)}
                    placeholder="e.g. College Test"
                    className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-[#4F46E5] focus:outline-none focus:ring-1 focus:ring-[#4F46E5] dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Progress state */}
        {submitting && (
          <div className="mt-4 space-y-2 rounded-lg border border-indigo-200 bg-indigo-50/50 p-3 dark:border-indigo-900/60 dark:bg-indigo-950/20">
            <div className="flex items-center justify-between gap-2 text-xs font-medium text-indigo-800 dark:text-indigo-300">
              <span className="flex items-center gap-2">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                {stage || 'Analyzing media…'}
              </span>
              <span>{progress}%</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-indigo-100 dark:bg-indigo-950">
              <div
                className="h-full rounded-full bg-[#4F46E5] transition-all duration-300"
                style={{ width: `${Math.max(4, progress)}%` }}
              />
            </div>
            <div className="flex justify-end">
              <button
                onClick={cancelAnalysis}
                className="text-[11px] font-medium text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* Error banner */}
        {error && (
          <div className="mt-4 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2.5 text-xs text-red-700 dark:border-red-900/70 dark:bg-red-950/30 dark:text-red-300">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Action */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-900/60">
          <div className="text-[11px] text-slate-600 dark:text-slate-400">
            <span className="font-medium text-slate-800 dark:text-slate-200">Analysis Depth:</span>{' '}
            {analysisMode === 'advanced'
              ? 'Secondary CF check on all tiles · denser adaptive FPS · overlapping 2.5s audio windows'
              : 'Fast CPU · YuNet face quality · secondary CF check on flagged regions'}
          </div>
          <div className="inline-flex rounded-md border border-slate-200 bg-white p-0.5 text-[11px] font-medium dark:border-slate-700 dark:bg-slate-950">
            <button
              type="button"
              disabled={submitting}
              onClick={() => setAnalysisMode('standard')}
              className={`rounded px-2.5 py-1 transition-colors ${
                analysisMode === 'standard'
                  ? 'bg-[#4F46E5] text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              Standard
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => setAnalysisMode('advanced')}
              className={`rounded px-2.5 py-1 transition-colors ${
                analysisMode === 'advanced'
                  ? 'bg-[#4F46E5] text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              Advanced Forensic
            </button>
          </div>
        </div>

        <div className="mt-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            <span>Private workspace · Probabilistic forensic indicators</span>
          </div>
          <button
            type="button"
            disabled={!file || submitting}
            onClick={() => runAnalysis()}
            className="inline-flex shrink-0 items-center gap-2 rounded-md bg-[#4F46E5] px-4 py-2 text-[13px] font-medium text-white shadow-sm transition-colors hover:bg-[#4338CA] disabled:cursor-not-allowed disabled:opacity-45"
          >
            {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Analyze Media
          </button>
        </div>
      </div>

      <DuplicateNameModal
        key={dupModal.attempted}
        open={dupModal.open}
        message={dupModal.message}
        attemptedTitle={dupModal.attempted}
        suggestions={dupModal.suggestions}
        busy={submitting}
        onCancel={() => setDupModal((d) => ({ ...d, open: false }))}
        onSelect={async (newTitle) => {
          setCustomTitle(newTitle);
          setDupModal((d) => ({ ...d, open: false }));
          await runAnalysis(newTitle);
        }}
      />

      <p className="mt-5 max-w-lg text-center text-[11px] leading-relaxed text-slate-400 dark:text-slate-500">
        REALVISION 3.1 (MediaDNA) combines PixelDNA, VideoDNA, AudioDNA, YuNet multi-face quality verification, secondary regional cross-verification, ELA, 2D FFT, and EXIF inspection.
        Predictions indicate statistical likelihood and do not conclusively prove authenticity.
      </p>
    </div>
  );
}
