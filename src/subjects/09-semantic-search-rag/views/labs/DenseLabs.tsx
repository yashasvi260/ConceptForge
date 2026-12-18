/** Concept labs for Module 09, lesson 3 (dense retrieval). Rankings come from the stored MiniLM vectors via
 *  data/dense.ts (pinned to the Python rankings in labs.test.tsx); a typed query is embedded live by the same model,
 *  loaded only when asked for. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { ModelRunError, ModelStatus } from "../../../../ml/ModelStatus";
import { useEmbeddings } from "../../../../ml/useEmbeddings";
import { bm25Scores, queryTerms } from "../../data/bm25";
import { BM25_RANKS, cosines, DENSE, DENSE_RANKS, denseScores, isCut, rankOf, rankOrder } from "../../data/dense";
import { docName, M09, QUERIES } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const f2 = (x: number) => x.toFixed(2);
const f3 = (x: number) => x.toFixed(3);
const find = (start: string) => {
  const i = QUERIES.findIndex((q) => q.q.startsWith(start));
  if (i < 0) throw new Error(`missing question: ${start}`);
  return i;
};
/** Featured: dense rescues a vocabulary mismatch, then cases where BM25's exact words win. */
export const DENSE_FEATURED = [
  find("What is the original meaning of the word Norman"),
  find("What modern city is located on the original Huguenot colony"),
  find("What year did King Sigismund"),
  find("What years did this occupation take place"),
  find("Who influenced Bismark besides his neighbors"),
];

function TopLists({ dense, bm25, gold }: { dense: number[]; bm25: number[]; gold?: number }) {
  const rows = (scores: number[], fmt: (x: number) => string) =>
    rankOrder(scores).slice(0, 5).map((d, r) => [r + 1, docName(d) + (d === gold ? " (gold)" : ""), fmt(scores[d]!)]);
  const at = (scores: number[]) => (gold === undefined ? undefined : rankOrder(scores).slice(0, 5).indexOf(gold));
  const act = (i: number | undefined) => (i === undefined || i < 0 ? undefined : i);
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      <DataTable label="Dense top 5" head={["rank", "dense (MiniLM)", "cosine"]} rows={rows(dense, f3)} active={act(at(dense))} />
      <DataTable label="BM25 top 5" head={["rank", "BM25", "score"]} rows={rows(bm25, f2)} active={act(at(bm25))} />
    </div>
  );
}

/** The live part: loads MiniLM (only once asked) and searches with a typed query. */
function OwnQuery() {
  const model = useEmbeddings();
  const [text, setText] = useState("");
  const [result, setResult] = useState<{ text: string; dense: number[] } | null>(null);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const run = async () => {
    if (!model.embedder || !text.trim()) return;
    setBusy(true);
    setFailed(false);
    try {
      const [v] = await model.embedder.embedSentences([text.trim()]);
      setResult({ text: text.trim(), dense: cosines(v!) });
    } catch {
      setFailed(true);
    } finally {
      setBusy(false);
    }
  };
  const bm = useMemo(() => (result ? bm25Scores(result.text) : null), [result]);
  return (
    <ModelStatus state={model}>
      <form className="flex flex-wrap items-end gap-2" onSubmit={(e) => { e.preventDefault(); void run(); }}>
        <label className="flex-1 text-sm">
          <span className="text-slate-300">Your own query</span>
          <input aria-label="Your own query" value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. where did the Normans come from" className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-sm text-slate-200" />
        </label>
        <button type="submit" disabled={busy || !text.trim()} className="rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-40">Search</button>
      </form>
      {failed && <ModelRunError />}
      {result && bm && (
        <>
          <TopLists dense={result.dense} bm25={bm} />
          <Status>
            &ldquo;{result.text}&rdquo;: best cosine {f3(Math.max(...result.dense))}. {queryTerms(result.text).length === 0 ? "No word survives the stop list, so BM25 scores every paragraph 0; dense search still ranks them all." : `BM25 matched ${queryTerms(result.text).length} word${queryTerms(result.text).length === 1 ? "" : "s"}.`}
          </Status>
        </>
      )}
    </ModelStatus>
  );
}

/** Lab: one question ranked by dense and by BM25 side by side; or a query of your own, embedded live. */
export function SearchLab() {
  const [qi, setQi] = useState(DENSE_FEATURED[0]!);
  const [live, setLive] = useState(false);
  const q = QUERIES[qi]!;
  const dense = useMemo(() => denseScores(qi), [qi]);
  const bm = useMemo(() => bm25Scores(q.q), [q.q]);
  const dr = rankOf(dense, q.gold), br = rankOf(bm, q.gold);
  return (
    <Panel title="Dense against BM25 for one question (343 paragraphs)">
      <Pick label="Question" value={String(qi)} options={DENSE_FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q }))} onChange={(v) => setQi(Number(v))} />
      <TopLists dense={dense} bm25={bm} gold={q.gold} />
      <Status>
        Gold paragraph ({docName(q.gold)}): rank {dr} with dense, rank {br} with BM25. Its cosine is {f3(dense[q.gold]!)}; the best cosine is {f3(Math.max(...dense))}.
        {isCut(q.gold) ? " This paragraph is longer than MiniLM reads, so its vector ignores the end." : ""}
      </Status>
      <div className="mt-3 border-t border-slate-800 pt-3">
        {live ? (
          <OwnQuery />
        ) : (
          <button type="button" onClick={() => setLive(true)} className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-800">
            Try your own query (loads MiniLM, about 30 MB the first time)
          </button>
        )}
      </div>
      <Note>Paragraph vectors were computed once with the same model this page loads; your query is embedded in your browser and compared with all 343.</Note>
    </Panel>
  );
}

type Side = "dense" | "bm25" | "both";
const STOP = new Set(M09.stop);
const words = (t: string) => new Set((t.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((w) => !STOP.has(w)));
const SHARE = QUERIES.map((q) => {
  const qw = words(q.q), dw = words(M09.docs[q.gold]!.text);
  return [...qw].filter((w) => dw.has(w)).length / Math.max(1, qw.size);
});

/** Lab: where each ranker wins, by how many of the question's words its paragraph shares, and the biggest disagreements. */
export function CompareLab() {
  const [side, setSide] = useState<Side>("dense");
  const idx = QUERIES.map((_, i) => i);
  const list =
    side === "both"
      ? idx.filter((i) => DENSE_RANKS[i]! > 10 && BM25_RANKS[i]! > 10)
      : idx
          .filter((i) => (side === "dense" ? DENSE_RANKS[i]! < BM25_RANKS[i]! : BM25_RANKS[i]! < DENSE_RANKS[i]!))
          .sort((a, b) => (side === "dense" ? 1 : -1) * ((DENSE_RANKS[a]! - BM25_RANKS[a]!) - (DENSE_RANKS[b]! - BM25_RANKS[b]!)));
  const mrr = (ranks: number[], ids: number[]) => f3(ids.reduce((s, i) => s + 1 / ranks[i]!, 0) / ids.length);
  const groups: [string, number[]][] = [
    ["under 1/3 of its words", idx.filter((i) => SHARE[i]! < 1 / 3)],
    ["1/3 to 2/3", idx.filter((i) => SHARE[i]! >= 1 / 3 && SHARE[i]! < 2 / 3)],
    ["2/3 or more", idx.filter((i) => SHARE[i]! >= 2 / 3)],
  ];
  const better = idx.filter((i) => DENSE_RANKS[i]! < BM25_RANKS[i]!).length;
  const worse = idx.filter((i) => BM25_RANKS[i]! < DENSE_RANKS[i]!).length;
  const either = idx.filter((i) => Math.min(DENSE_RANKS[i]!, BM25_RANKS[i]!) <= 10).length;
  return (
    <Panel title="Who wins where (500 questions)">
      <div className="grid grid-cols-3 gap-2">
        <Stat label="dense ahead" value={String(better)} />
        <Stat label="BM25 ahead" value={String(worse)} />
        <Stat label="either in top 10" value={`${either}/500`} />
      </div>
      <DataTable label="MRR by word overlap" head={["question words in its gold paragraph", "questions", "BM25 MRR", "dense MRR"]} rows={groups.map(([l, ids]) => [l, ids.length, mrr(BM25_RANKS, ids), mrr(DENSE_RANKS, ids)])} />
      <div className="mt-3">
        <Segmented label="Show" value={side} options={[{ value: "dense", label: "dense far ahead" }, { value: "bm25", label: "BM25 far ahead" }, { value: "both", label: "both miss the top 10" }]} onChange={setSide} />
      </div>
      <DataTable label="Questions" head={["question", "gold", "BM25 rank", "dense rank"]} rows={list.slice(0, 8).map((i) => [QUERIES[i]!.q, docName(QUERIES[i]!.gold), BM25_RANKS[i]!, DENSE_RANKS[i]!])} />
      <Status>
        {side === "both" ? `${list.length} questions defeat both rankers.` : `${list.length} questions where ${side === "dense" ? "dense" : "BM25"} ranks the gold paragraph higher; the 8 biggest gaps are shown.`}
      </Status>
      <Note>Word overlap here is the share of the question&rsquo;s words (after stop words) that also appear in its gold paragraph. SQuAD&rsquo;s questions were written while reading the paragraph, so most share a lot.</Note>
    </Panel>
  );
}

const BINS = Array.from({ length: 14 }, (_, i) => 0.2 + i * 0.05);
const TOP_A = DENSE.rows.map((r) => r.topScores[0]!);
const TOP_U = DENSE.noAnswer.map((r) => r.topScores[0]!);

/** Lab: dense search always returns a best paragraph; can a cut-off on its cosine spot the unanswerable questions? */
export function UnanswerableLab() {
  const [cut, setCut] = useState(0.5);
  const hist = (xs: number[]) => BINS.map((b) => xs.filter((x) => x >= b && x < b + 0.05).length / xs.length);
  const ha = hist(TOP_A), hu = hist(TOP_U);
  const peak = Math.max(...ha, ...hu);
  const refA = TOP_A.filter((x) => x < cut).length, refU = TOP_U.filter((x) => x < cut).length;
  const confident = [...DENSE.noAnswer].sort((a, b) => b.topScores[0]! - a.topScores[0]!).slice(0, 3);
  return (
    <Panel title="Unanswerable questions still get a top paragraph">
      <Slider label="Refuse below this top cosine" value={cut} min={0.2} max={0.9} step={0.01} onChange={setCut} format={f2} />
      <svg role="img" aria-label="Top cosine histogram" viewBox="0 0 280 90" className="mt-2 w-full">
        {BINS.map((b, i) => (
          <g key={b}>
            <rect x={i * 20 + 1} y={80 - (ha[i]! / peak) * 75} width={8} height={(ha[i]! / peak) * 75} fill="var(--color-sky-400)" opacity={b + 0.05 <= cut ? 0.35 : 1} />
            <rect x={i * 20 + 10} y={80 - (hu[i]! / peak) * 75} width={8} height={(hu[i]! / peak) * 75} fill="var(--color-amber-400)" opacity={b + 0.05 <= cut ? 0.35 : 1} />
          </g>
        ))}
        <line x1={((cut - 0.2) / 0.05) * 20} x2={((cut - 0.2) / 0.05) * 20} y1={0} y2={82} stroke="var(--color-rose-400)" strokeDasharray="3 2" />
      </svg>
      <p className="text-[11px] text-slate-500">Top cosine from 0.20 to 0.90: blue = 500 answerable questions, amber = 100 unanswerable (each as a share of its group).</p>
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="unanswerable refused" value={`${refU}/100`} tone="good" />
        <Stat label="answerable refused" value={`${refA}/500`} tone={refA > 50 ? "bad" : "neutral"} />
      </div>
      <DataTable label="Most confident unanswerable questions" head={["unanswerable question", "top paragraph", "cosine"]} rows={confident.map((r) => [r.q, docName(r.top[0]!), f3(r.topScores[0]!)])} />
      <Status>
        Refusing below {f2(cut)} turns away {refU} of 100 unanswerable questions and {refA} of 500 answerable ones.
      </Status>
      <Note>SQuAD wrote these questions to look answerable from the same articles: the paragraph each was written from ranks first for {DENSE.noAnswer.filter((r) => r.srcRank === 1).length} of 100.</Note>
    </Panel>
  );
}
