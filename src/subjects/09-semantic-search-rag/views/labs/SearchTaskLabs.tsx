/** Concept labs for Module 09, lesson 1 (what search is measured on). Rankings come from data/lesson.json (the naive
 *  word-overlap ranker, scripts/make-m09-lesson-data.py); every score is computed here with data/lesson.ts. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import {
  averagePrecision, docName, FEATURED, M09, N_DOCS, ndcgAt, overlap, precisionAt, QUERIES, randomExpected, recallAt,
  reciprocalRank, TIE_LABEL, goldRank, wilson, type TieMode,
} from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const GRADE_LABEL = ["—", "holds an answer", "gold"];

/** Lab: one question's top 10 under word overlap, with SQuAD's judgment and our looser one. */
export function RankingLab() {
  const [i, setI] = useState(FEATURED[0]!);
  const q = QUERIES[i]!;
  const grade = (d: number) => (d === q.gold ? 2 : q.loose.includes(d) ? 1 : 0);
  const rows = q.top.map((d, r) => [r + 1, docName(d), q.topScores[r]!, GRADE_LABEL[grade(d)]!, M09.docs[d]!.text.slice(0, 70) + "…"]);
  const above = q.looseRanks.filter((r) => r < q.goldRank).length;
  const options = [
    ...FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q })),
    ...(FEATURED.includes(i) ? [] : [{ value: String(i), label: q.q }]),
  ];
  return (
    <Panel title="One question, ranked by shared words (343 paragraphs)">
      <Pick label="Question" value={String(i)} options={options} onChange={(v) => setI(Number(v))} />
      <div className="mt-2">
        <Slider label="Or any of the 500 questions" value={i} min={0} max={QUERIES.length - 1} onChange={(v) => setI(Math.round(v))} format={(j) => `#${j + 1}`} />
      </div>
      <p className="mt-2 text-xs text-slate-400">Answer{q.answers.length > 1 ? "s" : ""}: {q.answers.map((a) => `“${a}”`).join(", ")}</p>
      <DataTable label="Top 10" head={["rank", "paragraph", "words shared", "judged", "text"]} rows={rows} active={q.goldRank <= 10 ? q.goldRank - 1 : undefined} />
      <Status>
        The gold paragraph ({docName(q.gold)}) is at rank {q.goldRank}
        {q.tied > 1 ? `, tied with ${q.tied - 1} other paragraph${q.tied > 2 ? "s" : ""} on ${q.goldScore} shared word${q.goldScore === 1 ? "" : "s"}` : ""}: reciprocal rank {f3(1 / q.goldRank)}.
        {q.loose.length ? ` ${q.loose.length} other paragraph${q.loose.length > 1 ? "s hold" : " holds"} an answer's text${above ? `, ${above} of them ranked above the gold one` : ""}.` : " No other paragraph holds an answer's text."}
      </Status>
      <Note>SQuAD judges only the paragraph each question was written from. Read the paragraphs marked “holds an answer”: some answer the question, some just contain the same words.</Note>
    </Panel>
  );
}

/** Lab: a ranking you edit by hand, with all six scores live. */
export function MetricsLab() {
  const [grades, setGrades] = useState<number[]>([1, 2, 0, 0, 0, 0, 0, 0, 0, 0]);
  const [missed, setMissed] = useState(1);
  const [k, setK] = useState(10);
  const judged = [...grades.filter((g) => g > 0), ...Array<number>(missed).fill(1)];
  const total = judged.length;
  const cycle = (r: number) => setGrades((old) => old.map((g, j) => (j === r ? (g + 1) % 3 : g)));
  return (
    <Panel title="Build a ranking and watch the scores">
      <p className="text-xs text-slate-400">Click a rank to cycle its grade: not relevant → partly relevant (1) → highly relevant (2).</p>
      <div className="mt-2 grid grid-cols-10 gap-1" role="group" aria-label="Ranking">
        {grades.map((g, r) => (
          <button
            key={r}
            type="button"
            aria-label={`rank ${r + 1}: grade ${g}`}
            onClick={() => cycle(r)}
            className={`rounded-md border px-1 py-2 text-center font-mono text-xs ${r < k ? "" : "opacity-40"} ${
              g === 2 ? "border-emerald-500 bg-emerald-500/20 text-emerald-200" : g === 1 ? "border-amber-500 bg-amber-500/15 text-amber-200" : "border-slate-700 bg-slate-950 text-slate-500"
            }`}
          >
            {r + 1}
            <span className="block">{g}</span>
          </button>
        ))}
      </div>
      <div className="mt-3 grid grid-cols-2 gap-3">
        <Slider label="K (cut-off)" value={k} min={1} max={10} onChange={(v) => setK(Math.round(v))} />
        <Slider label="Relevant documents never retrieved" value={missed} min={0} max={3} onChange={(v) => setMissed(Math.round(v))} hint="judged grade 1, not in the list" />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label={`recall@${k}`} value={f3(recallAt(grades, k, total))} sub="relevant found / all relevant" />
        <Stat label={`precision@${k}`} value={f3(precisionAt(grades, k))} sub="relevant / K" />
        <Stat label="reciprocal rank" value={f3(reciprocalRank(grades))} sub="1 / first relevant rank" />
        <Stat label="average precision" value={f3(averagePrecision(grades, total))} sub="every relevant rank counts" />
        <Stat label={`nDCG@${k}`} value={f3(ndcgAt(grades, k, judged))} sub="grades, log discount" />
        <Stat label="relevant judged" value={String(total)} sub={`${missed} never retrieved`} />
      </div>
      <Status>
        {total === 0
          ? "Nothing is relevant: every score is 0, so a question like this tells you nothing about the ranker."
          : `${grades.slice(0, k).filter((g) => g > 0).length} of ${total} relevant documents are in the top ${k}. Reciprocal rank only sees the first; average precision and nDCG see them all.`}
      </Status>
      <Note>Binary scores (recall, precision, reciprocal rank, AP) count any grade above 0 as relevant; only nDCG uses the grade itself.</Note>
    </Panel>
  );
}

/** Lab: random, word overlap (three tie rules) and an oracle on all 500 questions. */
export function RankersLab() {
  const [mode, setMode] = useState<TieMode>("shuffle");
  const [k, setK] = useState(10);
  const o = overlap(mode, k), r = randomExpected(k);
  const hits = QUERIES.filter((q) => goldRank(q, mode) <= k).length;
  const [lo, hi] = wilson(hits, QUERIES.length);
  const best = overlap("for", k).hitAt, worst = overlap("against", k).hitAt;
  const buckets: [string, (x: number) => boolean][] = [["1", (x) => x === 1], ["2", (x) => x === 2], ["3–5", (x) => x >= 3 && x <= 5], ["6–10", (x) => x >= 6 && x <= 10], ["11–50", (x) => x >= 11 && x <= 50], ["51+", (x) => x > 50]];
  const counts = buckets.map(([, f]) => QUERIES.filter((q) => f(goldRank(q, mode))).length);
  return (
    <Panel title="Four rankers on the 500 questions (gold paragraph only)">
      <Segmented label="Word overlap: break ties" value={mode} options={(Object.keys(TIE_LABEL) as TieMode[]).map((m) => ({ value: m, label: TIE_LABEL[m] }))} onChange={setMode} />
      <div className="mt-3">
        <Slider label="K" value={k} min={1} max={50} onChange={(v) => setK(Math.round(v))} />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label={`random: recall@${k}`} value={f3(r.hitAt)} sub={`MRR ${f3(r.mrr)}`} tone="bad" />
        <Stat label={`overlap: recall@${k}`} value={f3(o.hitAt)} sub={`MRR ${f3(o.mrr)} · nDCG@10 ${f3(o.ndcg10)}`} tone="warn" />
        <Stat label={`oracle: recall@${k}`} value="1.000" sub="MRR 1.000" tone="good" />
      </div>
      <div className="mt-3 space-y-1" aria-hidden>
        {buckets.map(([label], j) => (
          <div key={label} className="flex items-center gap-2 text-[11px] text-slate-400">
            <span className="w-12 text-right font-mono">{label}</span>
            <span className="h-2 rounded bg-sky-400/70" style={{ width: `${(counts[j]! / QUERIES.length) * 260}px` }} />
            <span className="font-mono">{counts[j]}</span>
          </div>
        ))}
      </div>
      <Status>
        Word overlap finds the gold paragraph in the top {k} for {hits} of {QUERIES.length} questions: recall@{k} {f3(o.hitAt)}, 95% interval {f3(lo)}–{f3(hi)}.
        {" "}Tie-breaking alone moves it between {f3(worst)} and {f3(best)}.
      </Status>
      <Note>Bars: where the gold paragraph landed, out of {N_DOCS} paragraphs. With one relevant paragraph per question, recall@K is the hit rate and MAP equals MRR.</Note>
    </Panel>
  );
}
