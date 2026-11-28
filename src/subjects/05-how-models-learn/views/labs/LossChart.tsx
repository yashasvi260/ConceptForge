/** A small line chart of loss against training step, shared by the Module 05 run labs. */
export interface Series {
  label: string;
  points: [number, number][];
  color: string;
  dim?: boolean;
  dashed?: boolean;
  /** Marks where a run blew up (drawn as a cross at the last point). */
  diverged?: boolean;
  /** Draw a dot at every point (with no line when `line` is false). */
  dots?: boolean;
  line?: boolean;
}

const W = 320;
const H = 170;
const L = 30;
const R = 16;
const T = 8;
const B = 22;

export function LossChart({
  series,
  xMax,
  yMin,
  yMax,
  label,
  xLabel = "step",
  xMin = 0,
  xFormat = (v: number) => String(Math.round(v)),
  yFormat,
}: {
  series: Series[];
  xMax: number;
  yMin: number;
  yMax: number;
  label: string;
  xLabel?: string;
  /** Left edge of the x axis (default 0). */
  xMin?: number;
  /** Tick label for an x value (for log axes, pass x = log10(value) and format 10^x). */
  xFormat?: (v: number) => string;
  /** Tick label for a y value (default: fixed decimals chosen from the range). */
  yFormat?: (v: number) => string;
}) {
  const x = (s: number) => L + ((s - xMin) / (xMax - xMin)) * (W - L - R);
  const y = (v: number) => T + (1 - (Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin)) * (H - T - B);
  const yTicks = Array.from({ length: 5 }, (_, k) => yMin + (k * (yMax - yMin)) / 4);
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => xMin + f * (xMax - xMin));
  return (
    <figure className="mt-2">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="var(--color-slate-800)" strokeWidth={0.5} />
            <text x={L - 3} y={y(v) + 3} fontSize={8} textAnchor="end" fill="var(--color-slate-500)">{yFormat ? yFormat(v) : v.toFixed(yMax - yMin >= 100 ? 0 : yMax - yMin <= 1 ? 2 : 1)}</text>
          </g>
        ))}
        {xTicks.map((s) => (
          <text key={s} x={x(s)} y={H - 8} fontSize={8} textAnchor="middle" fill="var(--color-slate-500)">{xFormat(s)}</text>
        ))}
        <text x={W - R} y={H - 1} fontSize={8} textAnchor="end" fill="var(--color-slate-500)">{xLabel}</text>
        {series.map((s) => {
          const pts = s.points.filter(([, v]) => Number.isFinite(v));
          const last = pts[pts.length - 1];
          return (
            <g key={s.label} opacity={s.dim ? 0.25 : 1}>
              {s.line !== false && (
                <polyline points={pts.map(([a, b]) => `${x(a).toFixed(1)},${y(b).toFixed(1)}`).join(" ")} fill="none" stroke={s.color} strokeWidth={1.8} strokeDasharray={s.dashed ? "4 3" : undefined} />
              )}
              {s.dots && pts.map(([a, b]) => <circle key={`${a},${b}`} cx={x(a)} cy={y(b)} r={2.6} fill={s.color} />)}
              {s.diverged && last && (
                <text x={x(last[0])} y={y(last[1]) + 3} fontSize={11} textAnchor="middle" fill={s.color}>✕</text>
              )}
            </g>
          );
        })}
      </svg>
      <figcaption className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs">
        {series.map((s) => (
          <span key={s.label} className={`inline-flex items-center gap-1 ${s.dim ? "text-slate-600" : "text-slate-300"}`}>
            <span className="inline-block h-0.5 w-4" style={{ backgroundColor: s.color }} />
            {s.label}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

export const PALETTE = ["var(--color-sky-400)", "var(--color-emerald-400)", "var(--color-amber-400)", "var(--color-rose-400)", "var(--color-violet-400)", "var(--color-slate-400)"];
