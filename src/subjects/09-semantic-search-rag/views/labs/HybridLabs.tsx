/** Concept labs for Module 09, lesson 6 (hybrid search). One question is fused live with data/hybrid.ts (pinned to the
 *  Python ranks in labs.test.tsx); the weight sweep and the paired comparison use the recorded totals and ranks from
 *  scripts/make-m09-lesson-data.py. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { rankOf, rankOrder } from "../../data/bm25";
import { discordant, fusedScores, HYBRID, mcnemarExact, scoresOf, type Halves, type Method, type Norm } from "../../data/hybrid";
import { docName, QUERIES } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const byText = (start: string) => {
  const i = QUERIES.findIndex((q) => q.q.startsWith(start));
  if (i < 0) throw new Error(`missing question: ${start}`);
  return i;
};
/** Featured: RRF loses BM25's clear first place; a total vocabulary mismatch no fusion rescues; dense wrong, BM25 right. */
export const HYBRID_FEATURED = [
  byText("What ruined Richard's plans to reach Acre"),
  byText("What is the original meaning of the word Norman"),
  byText("Who influenced Bismark besides his neighbors"),
  byText("X.25 uses what type network type"),
];
const METHODS: { value: Method; label: string }[] = [
  { value: "raw", label: "raw scores" },
  { value: "minmax", label: "min-max" },
  { value: "z", label: "z-score" },
  { value: "rrf", label: "RRF" },
];
const LABEL: Record<string, string> = { bm25: "BM25", dense: "dense", raw: "raw scores, α = 0.5", minmax: "min-max, α = 0.5", z: "z-score, α = 0.5", rrf: "RRF, k = 60" };
const f3 = (x: number) => x.toFixed(3);
const fmtP = (p: number) => (p >= 0.995 ? "1" : p.toPrecision(2));

/** Lab: one question's two rankings and their fusion, by any method and weight. */
export function ScoresLab() {
  const [qi, setQi] = useState(HYBRID_FEATURED[0]!);
  const [method, setMethod] = useState<Method>("rrf");
  const [alpha, setAlpha] = useState(0.5);
  const [k, setK] = useState("60");
  const q = QUERIES[qi]!;
  const { bm25, dense, br, dr } = scoresOf(qi);
  const fused = useMemo(() => fusedScores(qi, method, alpha, Number(k)), [qi, method, alpha, k]);
  const top = rankOrder(fused).slice(0, 5);
  const fr = rankOf(fused, q.gold);
  const gi = top.indexOf(q.gold);
  const fmt = (x: number) => (method === "rrf" ? x.toFixed(5) : method === "raw" ? x.toFixed(2) : f3(x));
  return (
    <Panel title="One question, fused four ways (343 paragraphs)">
      <Pick label="Question" value={String(qi)} options={HYBRID_FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q }))} onChange={(v) => setQi(Number(v))} />
      <div className="mt-2">
        <Segmented label="Fusion" value={method} options={METHODS} onChange={setMethod} />
      </div>
      <div className="mt-2">
        {method === "rrf" ? (
          <Segmented label="k" value={k} options={HYBRID.ks.map((x) => ({ value: String(x), label: String(x) }))} onChange={setK} />
        ) : (
          <Slider label="α (dense share of the vote)" value={alpha} min={0} max={1} step={0.05} onChange={setAlpha} format={(x) => x.toFixed(2)} />
        )}
      </div>
      <DataTable
        label="Fused top 5"
        head={["rank", "paragraph", "BM25 score (rank)", "cosine (rank)", "fused"]}
        rows={top.map((d, r) => [r + 1, docName(d) + (d === q.gold ? " (gold)" : ""), `${bm25[d]!.toFixed(2)} (${br[d]})`, `${f3(dense[d]!)} (${dr[d]})`, fmt(fused[d]!)])}
        active={gi < 0 ? undefined : gi}
      />
      <Status>
        Gold paragraph ({docName(q.gold)}): rank {fr} fused; rank {br[q.gold]} with BM25 and {dr[q.gold]} with dense search.
      </Status>
      <Note>
        {method === "rrf"
          ? "RRF adds 1/(k + rank) from each ranker: only positions count, not how far ahead a paragraph was."
          : method === "raw"
            ? "Raw scores: BM25 runs to tens, cosines stay below 1, so BM25 decides the order unless α is near 1."
            : "Each ranker's 343 scores are rescaled for this question, then weighted: α of dense, 1 − α of BM25."}
      </Note>
    </Panel>
  );
}

type Measure = "mrr" | "hit1" | "hit10";
type Half = "all" | "A" | "B";
const MEASURES: { value: Measure; label: string }[] = [{ value: "mrr", label: "MRR" }, { value: "hit1", label: "hit@1" }, { value: "hit10", label: "hit@10" }];
const HALVES: { value: Half; label: string }[] = [{ value: "all", label: "all 500" }, { value: "A", label: "half A" }, { value: "B", label: "half B" }];
const NORMS: { norm: Norm; label: string; color: string }[] = [
  { norm: "raw", label: "raw", color: "var(--color-slate-400)" },
  { norm: "minmax", label: "min-max", color: "var(--color-sky-400)" },
  { norm: "z", label: "z-score", color: "var(--color-amber-400)" },
];
const value = (h: Halves, half: Half, m: Measure) => {
  const s = h[half], n = half === "all" ? 500 : 250;
  return (m === "hit1" ? s[0] : m === "hit10" ? s[1] : s[2]) / n;
};
const W = 300, H = 150;

/** Lab: every weight for the three score fusions, against BM25, dense search and RRF (recorded totals). */
export function SweepLab() {
  const [m, setM] = useState<Measure>("mrr");
  const [half, setHalf] = useState<Half>("all");
  const [k, setK] = useState("60");
  const A = HYBRID.alphas;
  const series = NORMS.map((n) => HYBRID.sweep[n.norm].map((h) => value(h, half, m)));
  const rrfV = value(HYBRID.rrfK[HYBRID.ks.indexOf(Number(k))]!, half, m);
  const bm = series[0]![0]!, de = series[0]![A.length - 1]!;
  const all = [...series.flat(), rrfV];
  const lo = Math.floor(Math.min(...all) * 20) / 20, hi = Math.min(1, Math.ceil(Math.max(...all) * 20) / 20);
  const sx = (a: number) => a * W, sy = (v: number) => H - ((v - lo) / (hi - lo)) * H;
  const best = series.map((s) => s.reduce((b, v, i) => (v > s[b]! ? i : b), 0));
  const label = MEASURES.find((x) => x.value === m)!.label;
  return (
    <Panel title="Every weight, and RRF">
      <div className="grid gap-2 sm:grid-cols-3">
        <Segmented label="Measure" value={m} options={MEASURES} onChange={setM} />
        <Segmented label="Questions" value={half} options={HALVES} onChange={setHalf} />
        <Segmented label="RRF k" value={k} options={HYBRID.ks.map((x) => ({ value: String(x), label: String(x) }))} onChange={setK} />
      </div>
      <svg role="img" aria-label={`${label} against the weight α`} viewBox={`-34 -8 ${W + 44} ${H + 28}`} className="mt-3 w-full max-w-lg">
        <line x1={0} x2={W} y1={H} y2={H} stroke="var(--color-slate-600)" />
        <line x1={0} x2={0} y1={0} y2={H} stroke="var(--color-slate-600)" />
        {[lo, (lo + hi) / 2, hi].map((v) => <text key={v} x={-4} y={sy(v) + 3} textAnchor="end" fontSize={8} fill="var(--color-slate-400)">{v.toFixed(3)}</text>)}
        <text x={0} y={H + 12} fontSize={8} fill="var(--color-slate-400)">α = 0: BM25 only</text>
        <text x={W} y={H + 12} textAnchor="end" fontSize={8} fill="var(--color-slate-400)">α = 1: dense only</text>
        <line x1={0} x2={W} y1={sy(rrfV)} y2={sy(rrfV)} stroke="var(--color-rose-400)" strokeDasharray="4 3" />
        <text x={W - 2} y={sy(rrfV) - 3} textAnchor="end" fontSize={8} fill="var(--color-rose-400)">RRF, k = {k}</text>
        {NORMS.map((n, ni) => (
          <g key={n.norm}>
            <polyline fill="none" stroke={n.color} strokeWidth={1.5} points={series[ni]!.map((v, i) => `${sx(A[i]!)},${sy(v)}`).join(" ")} />
            <circle cx={sx(A[best[ni]!]!)} cy={sy(series[ni]![best[ni]!]!)} r={3} fill={n.color} />
          </g>
        ))}
      </svg>
      <p className="text-[11px] text-slate-500">Lines: raw scores (grey), min-max (blue), z-score (amber); a dot marks each one&rsquo;s best α. Dashed: RRF.</p>
      <div className="mt-2 grid grid-cols-3 gap-2">
        {NORMS.map((n, ni) => <Stat key={n.norm} label={`${n.label}: best α`} value={A[best[ni]!]!.toFixed(2)} sub={`${label} ${f3(series[ni]![best[ni]!]!)}`} />)}
      </div>
      <Status>
        {HALVES.find((x) => x.value === half)!.label}, {label}: BM25 alone {f3(bm)}, dense alone {f3(de)}, RRF (k = {k}) {f3(rrfV)}; z-score fusion peaks at α = {A[best[2]!]!.toFixed(2)} with {f3(series[2]![best[2]!]!)}.
      </Status>
      <Note>Half A is the first 250 questions, half B the rest. Choose α on one half and read the other: the best α on B is not the one you would have picked.</Note>
    </Panel>
  );
}

const RANKINGS = ["z", "minmax", "raw", "rrf", "bm25", "dense"] as const;
type RankingName = (typeof RANKINGS)[number];

/** Lab: two rankings paired by question (recorded gold ranks): who is right alone, and McNemar's exact test. */
export function PairedLab() {
  const [x, setX] = useState<RankingName>("z");
  const [y, setY] = useState<RankingName>("bm25");
  const [at, setAt] = useState("1");
  const K = Number(at);
  const rx = HYBRID.ranks[x], ry = HYBRID.ranks[y];
  const { xOnly, yOnly } = discordant(rx, ry, K);
  const p = mcnemarExact(xOnly.length, yOnly.length);
  const opts = RANKINGS.map((r) => ({ value: r, label: LABEL[r]! }));
  const rows = [...xOnly.slice(0, 4).map((i) => [LABEL[x]!, i]), ...yOnly.slice(0, 4).map((i) => [LABEL[y]!, i])] as [string, number][];
  return (
    <Panel title="Paired comparison (500 questions)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Ranking" value={x} options={opts} onChange={(v) => setX(v as RankingName)} />
        <Pick label="Against" value={y} options={opts} onChange={(v) => setY(v as RankingName)} />
      </div>
      <div className="mt-2">
        <Segmented label="Right means" value={at} options={[{ value: "1", label: "gold at rank 1" }, { value: "10", label: "gold in the top 10" }]} onChange={setAt} />
      </div>
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label={`${LABEL[x]} only`} value={String(xOnly.length)} />
        <Stat label={`${LABEL[y]} only`} value={String(yOnly.length)} />
        <Stat label="exact McNemar p" value={fmtP(p)} tone={p < 0.05 ? "good" : "neutral"} />
      </div>
      <DataTable label="Questions only one gets right" head={["right alone", "question", LABEL[x]!, LABEL[y]!]} rows={rows.map(([who, i]) => [who, QUERIES[i]!.q, rx[i]!, ry[i]!])} />
      <Status>
        At hit@{K}, {LABEL[x]} alone is right on {xOnly.length} questions and {LABEL[y]} alone on {yOnly.length}: exact McNemar p = {fmtP(p)}.
      </Status>
      <Note>Questions both get right, or both miss, say nothing about which is better; McNemar&rsquo;s test uses only the ones they disagree on (Module 08).</Note>
    </Panel>
  );
}
