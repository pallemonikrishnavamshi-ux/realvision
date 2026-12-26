import { VideoDurationBucket } from '../utils/videoBreakdown';

interface VideoDurationDonutProps {
  buckets: VideoDurationBucket[];
  totalDurationS: number;
  onSelectBucket?: (bucket: VideoDurationBucket) => void;
}

/**
 * Lightweight, accessible SVG donut chart showing exact non-overlapping
 * video duration percentages estimated from sampled-frame analysis.
 */
export function VideoDurationDonut({
  buckets,
  totalDurationS,
  onSelectBucket,
}: VideoDurationDonutProps) {
  const size = 148;
  const stroke = 20;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;

  let cumulativePct = 0;
  const nonZero = buckets.filter((b) => b.percentage > 0);
  const flaggedPct = buckets.find((b) => b.key === 'ai_generated')?.percentage ?? 0;

  return (
    <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-4 dark:border-slate-800 dark:bg-slate-900/50">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
          Estimated Video Content Breakdown
        </h4>
        <span className="text-[11px] text-slate-500 dark:text-slate-400">
          Total: {totalDurationS.toFixed(2)}s (100.0%)
        </span>
      </div>

      <div className="flex flex-col items-center gap-5 sm:flex-row sm:items-center">
        {/* Crisp SVG Donut */}
        <div className="relative shrink-0" style={{ width: size, height: size }}>
          <svg
            width={size}
            height={size}
            viewBox={`0 0 ${size} ${size}`}
            className="-rotate-90"
            role="img"
            aria-label="Estimated video content duration donut chart"
          >
            <circle
              cx={size / 2}
              cy={size / 2}
              r={radius}
              fill="none"
              stroke="currentColor"
              strokeWidth={stroke}
              className="text-slate-200 dark:text-slate-800"
            />
            {nonZero.map((b) => {
              const dashLen = (b.percentage / 100) * circumference;
              const dashOffset = -((cumulativePct / 100) * circumference);
              cumulativePct += b.percentage;
              const clickable = Boolean(b.firstSegment && onSelectBucket);
              return (
                <circle
                  key={b.key}
                  cx={size / 2}
                  cy={size / 2}
                  r={radius}
                  fill="none"
                  stroke={b.color}
                  strokeWidth={stroke}
                  strokeDasharray={`${dashLen} ${circumference}`}
                  strokeDashoffset={dashOffset}
                  className={clickable ? 'cursor-pointer transition-opacity hover:opacity-80' : ''}
                  onClick={() => clickable && onSelectBucket?.(b)}
                >
                  <title>
                    {b.label}: {b.percentage.toFixed(1)}% ({b.duration_s.toFixed(2)}s)
                  </title>
                </circle>
              );
            })}
          </svg>
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
            <span className="text-base font-semibold tabular-nums text-slate-900 dark:text-slate-100">
              {flaggedPct.toFixed(1)}%
            </span>
            <span className="text-[10px] leading-tight text-slate-500 dark:text-slate-400">
              Est. flagged
            </span>
          </div>
        </div>

        {/* Exact Legend Table */}
        <div className="w-full min-w-0 flex-1 space-y-2">
          {buckets.map((b) => {
            const clickable = Boolean(b.firstSegment && onSelectBucket);
            return (
              <button
                key={b.key}
                type="button"
                disabled={!clickable}
                onClick={() => clickable && onSelectBucket?.(b)}
                className={`flex w-full items-center justify-between gap-3 rounded-md border border-transparent px-2 py-1.5 text-left text-xs transition-colors ${
                  clickable
                    ? 'cursor-pointer hover:border-slate-200 hover:bg-white dark:hover:border-slate-700 dark:hover:bg-slate-800/70'
                    : 'cursor-default opacity-85'
                }`}
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-sm"
                    style={{ backgroundColor: b.color }}
                  />
                  <span className="truncate font-medium text-slate-700 dark:text-slate-200">
                    {b.label}
                  </span>
                </span>
                <span className="shrink-0 whitespace-nowrap tabular-nums text-slate-600 dark:text-slate-300">
                  <strong className="text-slate-900 dark:text-slate-100">{b.percentage.toFixed(1)}%</strong>
                  <span className="ml-1.5 text-[11px] text-slate-400">({b.duration_s.toFixed(2)}s)</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <p className="mt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
        Percentages are estimated strictly from non-overlapping sampled-frame intervals divided by total video duration
        (all four categories sum to 100.0%). They do <strong>not</strong> represent model confidence scores or definitive proof of authenticity.
        Click any populated category or timeline segment to jump to that timestamp.
      </p>
    </div>
  );
}
