import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Info } from 'lucide-react';
import { api } from '../services/api';
import { ModelPerformancePayload } from '../types';
import { formatParams, formatPercent } from '../utils/format';

export function ModelPerformancePage() {
  const [data, setData] = useState<ModelPerformancePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getModelPerformance()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load model metrics.'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="mx-auto max-w-5xl space-y-4 px-4 py-6 sm:px-6">
        <div className="h-24 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#111827]" />
        <div className="h-64 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#111827]" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-12">
        <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error || 'Model performance data unavailable.'}</span>
        </div>
      </div>
    );
  }

  const primaryEval = data.models.find((m) => m.selected) || data.models[0];

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-6 sm:px-6">
      <div>
        <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Model Performance
        </h2>
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
          Measured evaluation results loaded directly from held-out test artifacts. Aspirational targets are never reported as achieved scores.
        </p>
      </div>

      {!data.evaluated ? (
        <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/20 dark:text-amber-200">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">Not Evaluated Yet</p>
            <p className="mt-1 leading-relaxed">
              {data.notes || 'Run the evaluation script to populate genuine test metrics and confusion matrices.'}
            </p>
          </div>
        </div>
      ) : (
        <>
          {/* KPI strip from selected model */}
          {primaryEval && (
            <section className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              {[
                { label: 'Accuracy', value: formatPercent(primaryEval.accuracy) },
                { label: 'Precision', value: formatPercent(primaryEval.precision) },
                { label: 'Recall', value: formatPercent(primaryEval.recall) },
                { label: 'F1-Score', value: formatPercent(primaryEval.f1_score) },
                { label: 'ROC-AUC', value: primaryEval.roc_auc !== null ? primaryEval.roc_auc.toFixed(4) : 'Not Evaluated' },
              ].map((stat) => (
                <div
                  key={stat.label}
                  className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-[#111827]"
                >
                  <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    {stat.label}
                  </div>
                  <div className="mt-1.5 text-xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                    {stat.value}
                  </div>
                  <div className="mt-0.5 truncate text-[10px] text-slate-400">
                    {primaryEval.display_name}
                  </div>
                </div>
              ))}
            </section>
          )}

          {/* Confusion matrices for every evaluated model */}
          <section className="grid gap-4 md:grid-cols-2">
            {data.models.map((m) => (
              <div
                key={m.model_id}
                className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]"
              >
                <div className="mb-3 flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      Confusion Matrix — {m.display_name}
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      {m.dataset_name} (n={m.sample_count}, threshold={m.threshold.toFixed(2)})
                    </p>
                  </div>
                  {m.selected && (
                    <span className="inline-flex items-center gap-1 rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
                      <CheckCircle2 className="h-3 w-3" /> Selected
                    </span>
                  )}
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-center text-xs">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-[10px] uppercase text-slate-400">Actual \ Pred</th>
                        {m.confusion_matrix.labels.map((lbl) => (
                          <th key={lbl} className="p-2 font-medium text-slate-600 dark:text-slate-300">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {m.confusion_matrix.matrix.map((row, ri) => (
                        <tr key={ri}>
                          <th className="p-2 text-left font-medium text-slate-600 dark:text-slate-300">
                            {m.confusion_matrix.labels[ri]}
                          </th>
                          {row.map((val, ci) => {
                            const diag = ri === ci;
                            return (
                              <td
                                key={ci}
                                className={`border border-slate-200 p-3 text-sm font-semibold tabular-nums dark:border-slate-700 ${
                                  diag
                                    ? 'bg-indigo-50 text-[#4F46E5] dark:bg-indigo-950/40 dark:text-indigo-300'
                                    : 'bg-slate-50 text-slate-700 dark:bg-slate-900 dark:text-slate-300'
                                }`}
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500 dark:text-slate-400">
                  <span>FPR: {formatPercent(m.false_positive_rate)}</span>
                  <span>FNR: {formatPercent(m.false_negative_rate)}</span>
                  <span>Avg Latency: {m.avg_latency_ms.toFixed(0)} ms ({m.device})</span>
                </div>
              </div>
            ))}
          </section>

          {/* Model comparison table */}
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
            <h3 className="mb-3 text-sm font-semibold text-slate-900 dark:text-slate-100">
              Evaluated Model Comparison
            </h3>
            <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">Task</th>
                    <th className="px-3 py-2">Params</th>
                    <th className="px-3 py-2">Accuracy</th>
                    <th className="px-3 py-2">F1</th>
                    <th className="px-3 py-2">ROC-AUC</th>
                    <th className="px-3 py-2">Size</th>
                    <th className="px-3 py-2">Latency</th>
                    <th className="px-3 py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {data.models.map((m) => (
                    <tr key={m.model_id}>
                      <td className="px-3 py-2.5">
                        <div className="font-medium text-slate-900 dark:text-slate-100">{m.display_name}</div>
                        <div className="text-[11px] text-slate-400">{m.architecture}</div>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-slate-600 dark:text-slate-300">
                        {m.task.replace(/_/g, ' ')}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 tabular-nums text-slate-600 dark:text-slate-300">
                        {formatParams(m.parameter_count)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 font-medium tabular-nums text-slate-900 dark:text-slate-100">
                        {formatPercent(m.accuracy)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 tabular-nums text-slate-600 dark:text-slate-300">
                        {formatPercent(m.f1_score)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 tabular-nums text-slate-600 dark:text-slate-300">
                        {m.roc_auc !== null ? m.roc_auc.toFixed(4) : '—'}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 tabular-nums text-slate-600 dark:text-slate-300">
                        {m.model_size_mb !== null ? `${m.model_size_mb.toFixed(1)} MB` : '—'}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 tabular-nums text-slate-600 dark:text-slate-300">
                        {m.avg_latency_ms.toFixed(0)} ms
                      </td>
                      <td className="px-3 py-2.5">
                        {m.selected ? (
                          <span className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
                            Selected
                          </span>
                        ) : (
                          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-medium text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                            Benchmark
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Dataset Information */}
          {data.dataset && (
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Evaluation Dataset</h3>
              <div className="mt-3 grid gap-3 text-xs sm:grid-cols-2">
                <div>
                  <span className="text-slate-500">Dataset:</span>{' '}
                  <span className="font-medium text-slate-900 dark:text-slate-100">{data.dataset.name}</span>
                </div>
                <div>
                  <span className="text-slate-500">Source:</span>{' '}
                  <span className="font-mono text-[11px] text-slate-700 dark:text-slate-300">{data.dataset.source}</span>
                </div>
                <div>
                  <span className="text-slate-500">Split / Samples:</span>{' '}
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {data.dataset.split} · {data.dataset.total_samples} images
                  </span>
                </div>
                <div>
                  <span className="text-slate-500">Class Distribution:</span>{' '}
                  <span className="text-slate-700 dark:text-slate-300">
                    {Object.entries(data.dataset.class_distribution)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(', ')}
                  </span>
                </div>
              </div>
              {data.dataset.notes && (
                <p className="mt-3 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  {data.dataset.notes}
                </p>
              )}
            </section>
          )}
        </>
      )}

      {/* True OS Process RAM & FPS Audit */}
      {data.ram_audit && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            CPU Runtime &amp; True OS Process Memory Benchmark
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Measured via Win32 <code className="font-mono text-[11px]">GetProcessMemoryInfo</code> (actual OS working set, including native PyTorch/OpenCV allocations).
          </p>
          <div className="mt-3 grid gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">After SMOGY V4 Load</div>
              <div className="mt-0.5 text-base font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                {data.ram_audit.rss_after_ai_load_mb.toFixed(1)} MB
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">Peak OS RSS (SMOGY + EffNet-B4)</div>
              <div className="mt-0.5 text-base font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                {data.ram_audit.peak_process_rss_mb.toFixed(1)} MB
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 dark:border-slate-800 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">Minimum Render Plan</div>
              <div className="mt-0.5 text-base font-semibold text-slate-900 dark:text-slate-100">
                2 GB RAM (Standard)
              </div>
            </div>
          </div>
          {data.ram_audit.fps_comparison && (
            <div className="mt-3 overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                  <tr>
                    <th className="px-3 py-1.5">Sampling Rate</th>
                    <th className="px-3 py-1.5">Frames</th>
                    <th className="px-3 py-1.5">Total Time</th>
                    <th className="px-3 py-1.5">Latency/Frame</th>
                    <th className="px-3 py-1.5">Flagged Duration</th>
                    <th className="px-3 py-1.5">Peak OS RSS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {Object.entries(data.ram_audit.fps_comparison).map(([k, v]) => (
                    <tr key={k}>
                      <td className="px-3 py-1.5 font-medium text-slate-800 dark:text-slate-200">{k.replace('_', ' ').toUpperCase()}</td>
                      <td className="px-3 py-1.5 tabular-nums">{v.frames}</td>
                      <td className="px-3 py-1.5 tabular-nums">{v.total_time_s.toFixed(2)}s</td>
                      <td className="px-3 py-1.5 tabular-nums">{v.avg_ms_per_frame.toFixed(0)} ms</td>
                      <td className="px-3 py-1.5 tabular-nums">{v.flagged_duration_s.toFixed(1)}s</td>
                      <td className="px-3 py-1.5 tabular-nums">{v.peak_rss_mb.toFixed(1)} MB</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Audio Deepfake Detection Section */}
      {data.audio_evaluation && data.audio_evaluation.models.length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Audio Synthetic Speech Detection — Model Comparison
            </h3>
            <span className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:border-emerald-900/60 dark:bg-emerald-950/30 dark:text-emerald-300">
              Selected: Gustking XLS-R 53 (v5.0-xlsr)
            </span>
          </div>
          <p className="mb-3 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
            Evaluated independently on <strong className="text-slate-700 dark:text-slate-300">{data.audio_evaluation.dataset}</strong>.
            <strong className="text-slate-700 dark:text-slate-300"> Gustking/wav2vec2-large-xlsr-deepfake-audio-classification</strong> (Apache-2.0, multilingual XLS-R 53) strongly outperformed all 6 lightweight alternatives (ROC-AUC 0.9011, EER 13.33% vs 35%–62%).
          </p>
          <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                <tr>
                  <th className="px-3 py-2">Candidate Model</th>
                  <th className="px-3 py-2">License</th>
                  <th className="px-3 py-2">Size</th>
                  <th className="px-3 py-2">Accuracy</th>
                  <th className="px-3 py-2">F1</th>
                  <th className="px-3 py-2">ROC-AUC</th>
                  <th className="px-3 py-2">EER</th>
                  <th className="px-3 py-2">Latency</th>
                  <th className="px-3 py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {[...data.audio_evaluation.models]
                  .sort((a, b) => b.roc_auc - a.roc_auc)
                  .map((am) => {
                    const isSel = am.model_id.includes('Gustking');
                    return (
                      <tr key={am.model_id} className={isSel ? 'bg-emerald-50/40 dark:bg-emerald-950/15' : ''}>
                        <td className="px-3 py-2">
                          <div className="font-mono text-[11px] font-medium text-slate-900 dark:text-slate-100">{am.model_id}</div>
                          <div className="text-[11px] text-slate-400">{am.architecture}</div>
                        </td>
                        <td className="px-3 py-2 uppercase text-slate-500">{am.license}</td>
                        <td className="whitespace-nowrap px-3 py-2 tabular-nums">{am.model_size_mb.toFixed(1)} MB</td>
                        <td className="whitespace-nowrap px-3 py-2 font-medium tabular-nums">{formatPercent(am.accuracy)}</td>
                        <td className="whitespace-nowrap px-3 py-2 tabular-nums">{formatPercent(am.f1_score)}</td>
                        <td className="whitespace-nowrap px-3 py-2 tabular-nums">{am.roc_auc.toFixed(4)}</td>
                        <td className="whitespace-nowrap px-3 py-2 tabular-nums">{formatPercent(am.equal_error_rate)}</td>
                        <td className="whitespace-nowrap px-3 py-2 tabular-nums">{am.avg_latency_ms.toFixed(0)} ms</td>
                        <td className="px-3 py-2">
                          {isSel ? (
                            <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
                              Selected
                            </span>
                          ) : (
                            <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] text-slate-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-400">
                              Benchmark
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Live Deployed Model Technical Information */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        <h3 className="mb-3 text-sm font-semibold text-slate-900 dark:text-slate-100">
          Deployed Model Technical Specifications
        </h3>
        <div className="grid gap-4 md:grid-cols-2">
          {data.live_models.map((m) => (
            <div
              key={m.id}
              className="min-w-0 rounded-lg border border-slate-200 bg-[#F8FAFC] p-4 text-xs dark:border-slate-800 dark:bg-slate-900/50"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    {m.task.replace(/_/g, ' ')}
                  </div>
                  <div className="mt-0.5 break-words text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {m.display_name}
                  </div>
                </div>
                <span
                  className={`shrink-0 whitespace-nowrap rounded border px-2 py-0.5 text-[10px] font-medium ${
                    m.loaded
                      ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300'
                      : 'border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {m.loaded ? 'Loaded' : 'Lazy (on first run)'}
                </span>
              </div>

              <dl className="mt-3 space-y-2 text-slate-600 dark:text-slate-400">
                <div className="flex flex-col gap-0.5 sm:flex-row sm:justify-between sm:gap-2">
                  <dt className="shrink-0 text-slate-400">Repository</dt>
                  <dd className="min-w-0 break-all font-mono text-[11px] text-slate-800 sm:text-right dark:text-slate-200">{m.id}</dd>
                </div>
                <div className="flex flex-col gap-0.5 sm:flex-row sm:justify-between sm:gap-2">
                  <dt className="shrink-0 text-slate-400">Architecture</dt>
                  <dd className="min-w-0 break-words text-slate-800 sm:text-right dark:text-slate-200">{m.architecture}</dd>
                </div>
                <div className="flex flex-col gap-0.5 sm:flex-row sm:justify-between sm:gap-2">
                  <dt className="shrink-0 text-slate-400">Parameters</dt>
                  <dd className="tabular-nums text-slate-800 sm:text-right dark:text-slate-200">
                    {m.parameter_count ? m.parameter_count.toLocaleString() : 'Calculated on load'}
                  </dd>
                </div>
                <div className="flex flex-col gap-0.5 sm:flex-row sm:justify-between sm:gap-2">
                  <dt className="shrink-0 text-slate-400">Input / Norm.</dt>
                  <dd className="min-w-0 break-words text-slate-800 sm:text-right dark:text-slate-200">{m.input_resolution}</dd>
                </div>
                <div className="flex flex-col gap-0.5 sm:flex-row sm:justify-between sm:gap-2">
                  <dt className="shrink-0 text-slate-400">Explainability</dt>
                  <dd className="min-w-0 break-words text-slate-800 sm:text-right dark:text-slate-200">{m.explainability}</dd>
                </div>
                <div className="flex flex-col gap-0.5 sm:flex-row sm:justify-between sm:gap-2">
                  <dt className="shrink-0 text-slate-400">License / Device</dt>
                  <dd className="text-slate-800 sm:text-right dark:text-slate-200">
                    {m.license} · {m.device.toUpperCase()}
                  </dd>
                </div>
              </dl>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
