/** Concept labs for Module 09, lesson 5 (vector indexes). Searches run live on the shipped HNSW graphs with
 *  data/vectorIndex.ts (pinned to the Python totals in labs.test.tsx); the sweep and filter tables are the recorded
 *  totals from scripts/make-m09-lesson-data.py. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { docName, QUERIES } from "../../data/lesson";
import {
  exactTop, filtered, GOLD, graph, hnswSearch, INDEX, K, N_PARAS, sims, type FilterMode, type FilterName, type Trace,
} from "../../data/vectorIndex";
import { DataTable, Note, Pick, Status } from "./shared";

const Q = GOLD.length;
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const byText = (start: string) => QUERIES.findIndex((q) => q.q.startsWith(start));
/** Featured: greedy search alone misses the nearest paragraph, ef = 10 finds it (lesson 4's norm question first). */
export const INDEX_FEATURED = [byText("What happens to the norm when a number is multiplied by p"), byText("Who was Louis XIV's main rival"), byText("What year did King Sigismund")];
const M_OPTIONS = INDEX.Ms.map((m) => ({ value: String(m), label: `M = ${m}` }));

const MAP = 300;
const xs = INDEX.xy.map((p) => p[0]), ys = INDEX.xy.map((p) => p[1]);
const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
const px = (i: number): [number, number] => [((INDEX.xy[i]![0] - x0) / (x1 - x0)) * MAP, MAP - ((INDEX.xy[i]![1] - y0) / (y1 - y0)) * MAP];

/** Lab: one question's walk through the graph, drawn on a 2-D map of the paragraphs. */
export function IndexWalkLab() {
  const [qi, setQi] = useState(INDEX_FEATURED[0]!);
  const [M, setM] = useState("8");
  const [ef, setEf] = useState(10);
  const k = Math.min(ef, K);
  const traces: Trace[] = [];
  const { ids, n } = hnswSearch(graph(Number(M)), qi, ef, { k, traces });
  const found = ids.slice(0, k);
  const exact = exactTop(qi, undefined, k);
  const inExact = new Set(exact), inFound = new Set(found);
  const visited = new Set(traces.flatMap((t) => t.visited));
  const path = traces.flatMap((t) => t.expanded.map((e) => [e, t.layer] as const));
  const s = sims(qi);
  const nearest = found[0] === exact[0];
  return (
    <Panel title="One search, walked through the graph">
      <Pick label="Question" value={String(qi)} options={INDEX_FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q }))} onChange={(v) => setQi(Number(v))} />
      <div className="mt-2 grid grid-cols-2 gap-3">
        <Segmented label="Links per paragraph (M)" value={M} options={M_OPTIONS} onChange={setM} />
        <Slider label="ef (results kept while searching)" value={ef} min={1} max={64} onChange={(v) => setEf(Math.round(v))} hint={ef < K ? `top ${ef} only` : "top 10"} />
      </div>
      <svg role="img" aria-label="Map of the 343 paragraphs" viewBox={`-6 -6 ${MAP + 12} ${MAP + 12}`} className="mt-3 w-full max-w-md">
        <polyline fill="none" stroke="var(--color-amber-400)" strokeWidth={1} strokeOpacity={0.7}
          points={path.map(([e]) => px(e).join(",")).join(" ")} />
        {INDEX.xy.map((_, i) => {
          const [x, y] = px(i);
          const fill = inFound.has(i) ? "var(--color-emerald-400)" : visited.has(i) ? "var(--color-sky-400)" : "var(--color-slate-600)";
          return (
            <g key={i}>
              <circle cx={x} cy={y} r={inFound.has(i) || inExact.has(i) ? 3.6 : 2} fill={fill} fillOpacity={visited.has(i) ? 0.95 : 0.45} />
              {inExact.has(i) && !inFound.has(i) && <circle cx={x} cy={y} r={5.5} fill="none" stroke="var(--color-rose-400)" strokeWidth={1.4} />}
            </g>
          );
        })}
      </svg>
      <Note>
        Each dot is a paragraph, placed by the first two principal components of its vector, so neighbours in 384
        dimensions can look far apart here. Blue: scored during the search. Green: returned. Red ring: in the exact top {k}
        but missed. The amber line joins the paragraphs expanded, in order, from the entry point down through {traces.length} layer{traces.length === 1 ? "" : "s"}.
      </Note>
      <Status>
        {n} comparisons out of {N_PARAS} paragraphs; found {found.filter((i) => inExact.has(i)).length} of the exact top {k}. {nearest ? "The nearest paragraph was found." : "The nearest paragraph was missed: the walk stopped at a local best."}
      </Status>
      <DataTable label="Results" head={["rank", "paragraph", "cosine", "in the exact top " + k]}
        rows={found.map((i, r) => [r + 1, `${docName(i)}${i === QUERIES[qi]!.gold ? " (gold)" : ""}`, s[i]!.toFixed(3), inExact.has(i) ? "yes" : "no"])} />
    </Panel>
  );
}

const W = 300, H = 150;
const COLORS = ["var(--color-rose-400)", "var(--color-amber-400)", "var(--color-sky-400)", "var(--color-emerald-400)"];

/** Lab: recall against exact search, against comparisons, for each M and ef (the recorded sweep). */
export function TradeoffLab() {
  const [M, setM] = useState("8");
  const [ef, setEf] = useState("10");
  const row = INDEX.sweep[M]!.find((r) => String(r[0]) === ef)!;
  const sx = (c: number) => (c / N_PARAS) * W;
  const yMin = 0.5;
  const sy = (r: number) => H - ((r - yMin) / (1 - yMin)) * H;
  return (
    <Panel title="Recall against cost (500 questions, top 10)">
      <div className="grid grid-cols-2 gap-3">
        <Segmented label="Links per paragraph (M)" value={M} options={M_OPTIONS} onChange={setM} />
        <Segmented label="ef" value={ef} options={INDEX.efs.map((e) => ({ value: String(e), label: String(e) }))} onChange={setEf} />
      </div>
      <svg role="img" aria-label="Recall against comparisons" viewBox={`-30 -8 ${W + 40} ${H + 28}`} className="mt-3 w-full max-w-lg">
        <line x1={0} x2={W} y1={H} y2={H} stroke="var(--color-slate-600)" />
        <line x1={0} x2={0} y1={0} y2={H} stroke="var(--color-slate-600)" />
        <line x1={W} x2={W} y1={0} y2={H} stroke="var(--color-slate-500)" strokeDasharray="3 3" />
        <text x={W} y={H + 12} textAnchor="end" fontSize={8} fill="var(--color-slate-400)">exact: 343</text>
        <text x={0} y={H + 12} fontSize={8} fill="var(--color-slate-400)">0 comparisons per question</text>
        {[0.5, 0.75, 1].map((r) => <text key={r} x={-4} y={sy(r) + 3} textAnchor="end" fontSize={8} fill="var(--color-slate-400)">{r}</text>)}
        {INDEX.Ms.map((m, mi) => {
          const pts = INDEX.sweep[String(m)]!.map(([, hits, comps]) => [sx(comps / Q), sy(hits / (K * Q))] as const);
          return (
            <g key={m} opacity={String(m) === M ? 1 : 0.45}>
              <polyline fill="none" stroke={COLORS[mi]} strokeWidth={String(m) === M ? 2 : 1} points={pts.map((p) => p.join(",")).join(" ")} />
              {pts.map(([x, y], j) => <circle key={j} cx={x} cy={y} r={String(m) === M && String(INDEX.efs[j]) === ef ? 4 : 2} fill={COLORS[mi]} />)}
              <text x={pts[0]![0] - 3} y={pts[0]![1] + 3} textAnchor="end" fontSize={8} fill={COLORS[mi]}>M={m}</text>
            </g>
          );
        })}
      </svg>
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="recall@10 against exact" value={pct(row[1] / (K * Q))} />
        <Stat label="comparisons per question" value={String(Math.round(row[2] / Q))} sub="exact: 343" />
        <Stat label="gold paragraph in the top 10" value={pct(row[3] / Q)} sub={`exact: ${pct(INDEX.exactGoldHits / Q)}`} />
      </div>
      <Status>
        M = {M}, ef = {ef}: {pct(row[1] / (K * Q))} of the exact top 10 in {Math.round(row[2] / Q)} comparisons per question, {(N_PARAS / (row[2] / Q)).toFixed(1)}× fewer than exact search.
      </Status>
      <Note>Recall here is against exact search: it says what the index loses, not whether the answer is right. The gold column shows what that loss costs the reader.</Note>
    </Panel>
  );
}

const MODES: { mode: FilterMode; label: string }[] = [
  { mode: "pre", label: "pre-filter: exact search of the allowed" },
  { mode: "post", label: "post-filter: search, then drop" },
  { mode: "keep", label: "walk through all, keep the allowed" },
  { mode: "drop", label: "walk only the allowed" },
];
const FILTERS: { value: FilterName; label: string }[] = [
  { value: "article", label: "the question's own article" },
  { value: "random10", label: "a random 10%" },
  { value: "random3", label: "a random 3%" },
];

/** Lab: the same filter, four ways (recorded totals), and what each returns for one question (live). */
export function FilterLab() {
  const [f, setF] = useState<FilterName>("random10");
  const [ef, setEf] = useState("10");
  const [qi, setQi] = useState(INDEX_FEATURED[0]!);
  const agg = INDEX.filters[f][ef]!;
  const one = useMemo(() => MODES.map(({ mode }) => filtered(f, qi, Number(ef), mode)), [f, qi, ef]);
  const rows = MODES.map(({ mode, label }, i) => {
    const [ret, found, comps] = agg[mode];
    return [label, (ret / Q).toFixed(2), (found / (K * Q)).toFixed(3), Math.round(comps / Q), `${one[i]!.ids.length} in ${one[i]!.n}`];
  });
  const post = agg.post;
  return (
    <Panel title="Filtered search, four ways (M = 8, top 10 allowed)">
      <Segmented label="Filter" value={f} options={FILTERS} onChange={setF} />
      <div className="mt-2 grid grid-cols-2 gap-3">
        <Segmented label="ef" value={ef} options={INDEX.filterEfs.map((e) => ({ value: String(e), label: String(e) }))} onChange={setEf} />
        <Pick label="One question" value={String(qi)} options={INDEX_FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q }))} onChange={(v) => setQi(Number(v))} />
      </div>
      <DataTable label="Filter methods" head={["method", "results returned", "recall@10 against exact", "comparisons per question", "this question: results in comparisons"]} rows={rows} />
      <Status>
        Post-filtering returns {(post[0] / Q).toFixed(2)} of 10 results on average with this filter; exact search of the allowed paragraphs returns all 10 in {Math.round(agg.pre[2] / Q)} comparisons.
      </Status>
      <Note>
        A filter that follows the topic (the question's own article) leaves the nearest paragraphs mostly allowed, so post-filtering works. A random one
        throws most of them away. Walking through every paragraph finds the allowed ones, but at a selective filter it scores nearly the whole collection.
      </Note>
    </Panel>
  );
}
