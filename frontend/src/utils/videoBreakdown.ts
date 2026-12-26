import { VideoSegment } from '../types';

export type BreakdownKey = 'ai_generated' | 'no_anomaly' | 'inconclusive' | 'unanalyzed';

export interface VideoDurationBucket {
  key: BreakdownKey;
  label: string;
  color: string;
  duration_s: number;
  percentage: number;
  firstSegment: VideoSegment | null;
}

/**
 * Computes exact, non-overlapping duration percentages from stored `video_segments`.
 * Works seamlessly for both newly generated and historical saved video analyses.
 * Guarantees all 4 categories sum to 100.0% of total video duration.
 */
export function computeVideoDurationBreakdown(
  segments: VideoSegment[] | null | undefined,
  totalDurationS: number | null | undefined
): VideoDurationBucket[] {
  const safeSegments = Array.isArray(segments)
    ? segments.filter(
        (s) =>
          s != null &&
          typeof s.start_time_s === 'number' &&
          Number.isFinite(s.start_time_s) &&
          typeof s.end_time_s === 'number' &&
          Number.isFinite(s.end_time_s) &&
          s.end_time_s > s.start_time_s
      )
    : [];

  const parsedTotal =
    typeof totalDurationS === 'number' && Number.isFinite(totalDurationS) && totalDurationS > 0
      ? totalDurationS
      : 0;
  const safeTotal = parsedTotal > 0
    ? parsedTotal
    : safeSegments.reduce((acc, s) => Math.max(acc, s.end_time_s), 0);

  const durations: Record<BreakdownKey, number> = {
    ai_generated: 0,
    no_anomaly: 0,
    inconclusive: 0,
    unanalyzed: 0,
  };
  const firstSeg: Record<BreakdownKey, VideoSegment | null> = {
    ai_generated: null,
    no_anomaly: null,
    inconclusive: null,
    unanalyzed: null,
  };

  // Sweep-line merge guard so overlapping timestamps can never be double-counted
  const sorted = [...safeSegments].sort((a, b) => a.start_time_s - b.start_time_s);
  let cursor = 0;
  for (const seg of sorted) {
    const start = Math.max(cursor, Math.max(0, seg.start_time_s));
    const end = safeTotal > 0 ? Math.min(safeTotal, seg.end_time_s) : seg.end_time_s;
    if (end <= start) continue;
    const len = end - start;
    cursor = end;

    let bucket: BreakdownKey = 'unanalyzed';
    if (seg.category === 'ai_generated' || seg.category === 'facial_manipulation') {
      bucket = 'ai_generated';
    } else if (seg.category === 'no_anomaly') {
      bucket = 'no_anomaly';
    } else if (seg.category === 'inconclusive') {
      bucket = 'inconclusive';
    }
    durations[bucket] += len;
    if (!firstSeg[bucket]) firstSeg[bucket] = seg;
  }

  // Any remaining uncovered video duration is strictly categorized as Unanalyzed
  const covered = durations.ai_generated + durations.no_anomaly + durations.inconclusive + durations.unanalyzed;
  if (safeTotal > covered) {
    durations.unanalyzed += safeTotal - covered;
  }

  const denom = safeTotal > 0 ? safeTotal : 1;
  const rawPcts = {
    ai_generated: (durations.ai_generated / denom) * 100,
    no_anomaly: (durations.no_anomaly / denom) * 100,
    inconclusive: (durations.inconclusive / denom) * 100,
    unanalyzed: (durations.unanalyzed / denom) * 100,
  };

  // Normalize rounding so displayed 1-decimal percentages sum to exactly 100.0%
  const rounded: Record<BreakdownKey, number> = {
    ai_generated: Math.round(rawPcts.ai_generated * 10) / 10,
    no_anomaly: Math.round(rawPcts.no_anomaly * 10) / 10,
    inconclusive: Math.round(rawPcts.inconclusive * 10) / 10,
    unanalyzed: Math.round(rawPcts.unanalyzed * 10) / 10,
  };
  const sumR = rounded.ai_generated + rounded.no_anomaly + rounded.inconclusive + rounded.unanalyzed;
  const diff = Math.round((100.0 - sumR) * 10) / 10;
  if (Math.abs(diff) > 0 && safeTotal > 0) {
    const largest = (['ai_generated', 'no_anomaly', 'inconclusive', 'unanalyzed'] as BreakdownKey[]).reduce(
      (best, k) => (durations[k] > durations[best] ? k : best),
      'no_anomaly'
    );
    rounded[largest] = Math.max(0, Math.round((rounded[largest] + diff) * 10) / 10);
  }

  const hasFaceFlag = safeSegments.some((s) => s.category === 'facial_manipulation');
  return [
    {
      key: 'ai_generated',
      label: hasFaceFlag ? 'Potential AI-generated / manipulated content' : 'Potential AI-generated content',
      color: '#EF4444',
      duration_s: Math.round(durations.ai_generated * 100) / 100,
      percentage: safeTotal > 0 ? rounded.ai_generated : 0,
      firstSegment: firstSeg.ai_generated,
    },
    {
      key: 'no_anomaly',
      label: 'No strong anomaly detected',
      color: '#10B981',
      duration_s: Math.round(durations.no_anomaly * 100) / 100,
      percentage: safeTotal > 0 ? rounded.no_anomaly : 0,
      firstSegment: firstSeg.no_anomaly,
    },
    {
      key: 'inconclusive',
      label: 'Inconclusive content',
      color: '#EAB308',
      duration_s: Math.round(durations.inconclusive * 100) / 100,
      percentage: safeTotal > 0 ? rounded.inconclusive : 0,
      firstSegment: firstSeg.inconclusive,
    },
    {
      key: 'unanalyzed',
      label: 'Unanalyzed content',
      color: '#94A3B8',
      duration_s: Math.round(durations.unanalyzed * 100) / 100,
      percentage: safeTotal > 0 ? rounded.unanalyzed : 0,
      firstSegment: firstSeg.unanalyzed,
    },
  ];
}
