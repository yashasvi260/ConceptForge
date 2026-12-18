/** Concept labs for Module 09, lesson 4 (chunking). Chunk boundaries and cut answers are computed live with
 *  data/chunking.ts (pinned to the Python counts in labs.test.tsx); retrieval results are the recorded settings
 *  (scripts/make-m09-lesson-data.py with scripts/make-m09-chunk-vectors.mjs). */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { ARTICLES, CHUNKING, chunksOf, cutCount, hitAt, holds, settingLabel, within, type Kind } from "../../data/chunking";
import { QUERIES } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const pct = (x: number) => `${Math.round(x * 100)}%`;
/** Featured: the first question whose answer 64-word chunks without overlap cut in two, then two from earlier lessons. */
const firstCut = CHUNKING.goldSpans.findIndex((spans) => {
  const [a] = spans[0]!;
  return !chunksOf(a, "fixed", 64, 0).some((c) => holds(a, c, spans));
});
const byText = (start: string) => QUERIES.findIndex((q) => q.q.startsWith(start));
export const CHUNK_FEATURED = [firstCut, byText("What year did King Sigismund"), byText("What is the original meaning of the word Norman")];

/** Lab: one answer in its article, with the chunk boundaries a setting draws around it. */
export function ChunkViewLab() {
  const [qi, setQi] = useState(CHUNK_FEATURED[0]!);
  const [kind, setKind] = useState<Kind>("fixed");
  const [size, setSize] = useState(64);
  const [overlap, setOverlap] = useState(0);
  const spans = CHUNKING.goldSpans[qi]!;
  const [art, s0, e0] = spans[0]!;
  const text = ARTICLES[art]!.text;
  const chunks = chunksOf(art, kind, size, overlap);
  const near = chunks.map((c, i) => [c, i] as const).filter(([[s, e]]) => e > s0 - 400 && s < e0 + 400);
  const holding = chunks.filter((c) => holds(art, c, spans)).length;
  const total = useMemo(() => cutCount(kind, size, overlap), [kind, size, overlap]);
  return (
    <Panel title="Chunk boundaries around one answer">
      <Pick label="Question" value={String(qi)} options={CHUNK_FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q }))} onChange={(v) => setQi(Number(v))} />
      <div className="mt-2">
        <Segmented label="Chunker" value={kind} options={[{ value: "fixed", label: "fixed words" }, { value: "sentences", label: "whole sentences" }, { value: "paragraphs", label: "SQuAD's paragraphs" }]} onChange={setKind} />
      </div>
      {kind !== "paragraphs" && (
        <div className="mt-2 grid grid-cols-2 gap-3">
          <Slider label="Size (words)" value={size} min={16} max={256} step={16} onChange={(v) => setSize(Math.round(v))} />
          {kind === "fixed" && <Slider label="Overlap" value={overlap} min={0} max={0.5} step={0.05} onChange={setOverlap} format={pct} />}
        </div>
      )}
      <ol aria-label="Chunks near the answer" className="mt-3 space-y-1 text-xs">
        {near.map(([[s, e], i]) => {
          const hit = holds(art, [s, e], spans);
          const from = Math.max(s, s0 - 160), to = Math.min(e, e0 + 160);
          const a0 = Math.max(from, Math.min(s0, to)), a1 = Math.max(a0, Math.min(e0, to));
          return (
            <li key={i} className={`rounded border px-2 py-1 ${hit ? "border-emerald-500/60 bg-emerald-500/10" : "border-slate-700"}`}>
              <span className="font-mono text-slate-500">#{i + 1} {hit ? "holds the answer" : s < e0 && e > s0 ? "has part of it" : ""} </span>
              <span className="text-slate-300">
                {from > s ? "… " : ""}{text.slice(from, a0)}<mark className="bg-amber-400/40 text-slate-100">{text.slice(a0, a1)}</mark>{text.slice(a1, to)}{to < e ? " …" : ""}
              </span>
            </li>
          );
        })}
      </ol>
      <Status>
        {holding === 0 ? "No chunk holds the whole answer: it is cut in two." : `${holding} chunk${holding === 1 ? " holds" : "s hold"} the whole answer.`} Over all 500 questions this setting makes {total.nChunks} chunks and cuts {total.cut} answer{total.cut === 1 ? "" : "s"}.
      </Status>
      <Note>Answer highlighted. Chunks are cut from {ARTICLES[art]!.title}, all {text.split(/\s+/).length.toLocaleString("en")} words of it, ignoring the paragraph breaks unless you choose paragraphs.</Note>
    </Panel>
  );
}

type Measure = "hit5" | "128" | "256" | "512" | "1024";
type Ranker = "dense" | "bm25";

/** Lab: every recorded setting by hit@5 or by hits within a word budget, for BM25 or dense. */
export function BudgetLab() {
  const [measure, setMeasure] = useState<Measure>("512");
  const [ranker, setRanker] = useState<Ranker>("dense");
  const [titles, setTitles] = useState(false);
  const score = (rows: number[][]) => (measure === "hit5" ? hitAt(rows, 5) : within(rows, Number(measure)));
  const shown = CHUNKING.settings.filter((s) => titles || !s.titled);
  const sorted = [...shown].sort((a, b) => score(b[ranker]) - score(a[ranker]));
  const best = sorted[0]!;
  return (
    <Panel title="Which chunking wins depends on how you count (500 questions)">
      <Segmented label="Measure" value={measure} options={[{ value: "hit5", label: "hit@5" }, ...CHUNKING.budgets.map((b) => ({ value: String(b) as Measure, label: `${b} words` }))]} onChange={setMeasure} />
      <div className="mt-2 flex flex-wrap items-center gap-3">
        <Segmented label="Ranker" value={ranker} options={[{ value: "dense", label: "dense (MiniLM)" }, { value: "bm25", label: "BM25" }]} onChange={setRanker} />
        <label className="flex items-center gap-1 text-xs text-slate-300">
          <input type="checkbox" checked={titles} onChange={(e) => setTitles(e.target.checked)} /> include title-in-front variants
        </label>
      </div>
      <div className="mt-3 space-y-1" aria-label="Settings ranked">
        {sorted.map((s) => (
          <div key={s.id} className="grid grid-cols-[minmax(0,14rem)_1fr_3.5rem] items-center gap-2 text-xs">
            <span className="truncate text-slate-300" title={settingLabel(s)}>{settingLabel(s)}</span>
            <span className="relative h-3 overflow-hidden rounded bg-slate-800">
              <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${score(s[ranker]) * 100}%`, backgroundColor: s === best ? "var(--color-emerald-400)" : "var(--color-sky-400)" }} />
            </span>
            <span className="text-right font-mono text-slate-400">{f3(score(s[ranker]))}</span>
          </div>
        ))}
      </div>
      <Status>
        Best by {measure === "hit5" ? "hit@5" : `answers within ${measure} words`} with {ranker === "dense" ? "dense search" : "BM25"}: {settingLabel(best)} ({f3(score(best[ranker]))}).
      </Status>
      <Note>hit@5 ignores how much text five chunks are: five whole articles are 20,000 words. A word budget asks what an LLM prompt can actually hold. A chunk longer than the budget never fits.</Note>
    </Panel>
  );
}

/** Lab: the chunks a setting makes, side by side: counts, sizes, cut answers, chunks the model can't read whole. */
export function ShapeLab() {
  const rows = CHUNKING.settings.filter((s) => !s.titled).map((s) => [settingLabel(s), s.nChunks, s.meanWords, s.cut, s.overModel]);
  const s64 = CHUNKING.settings.find((s) => s.id === "fixed-64-25")!;
  return (
    <Panel title="What each chunker produces">
      <div className="grid grid-cols-3 gap-2">
        <Stat label="articles" value="10" sub={`${CHUNKING.articles.reduce((n, a) => n + a.words, 0).toLocaleString("en")} words`} />
        <Stat label="64 words, 25% overlap" value={String(s64.nChunks)} sub="chunks to embed" />
        <Stat label="MiniLM reads" value="256" sub="word pieces, about 200 words" />
      </div>
      <DataTable label="Settings" head={["setting", "chunks", "mean words", "answers cut", "longer than MiniLM reads"]} rows={rows} />
      <Note>Overlap costs chunks (storage, embedding time) and repeats text in what you retrieve. Chunks longer than the model reads are embedded from their start only.</Note>
    </Panel>
  );
}
