/** Concept labs for Module 09, lesson 2 (BM25). Scores are computed live with data/bm25.ts, which labs.test.tsx pins
 *  to the Python rankings; the k1 × b grid is recorded (scripts/make-m09-lesson-data.py). */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { AVGDL, BM25, bm25Scores, cell, df, DOC_LEN, idf, idfRobertson, queryTerms, rankOf, rankOrder, tfOf, tfPart } from "../../data/bm25";
import { docName, N_DOCS, QUERIES } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const f2 = (x: number) => x.toFixed(2);
const f3 = (x: number) => x.toFixed(3);
const find = (start: string) => {
  const i = QUERIES.findIndex((q) => q.q.startsWith(start));
  if (i < 0) throw new Error(`missing question: ${start}`);
  return i;
};
/** Featured: BM25 fixes word overlap's pick; a misspelling; a word-form mismatch neither ranker survives. */
export const BM25_FEATURED = [find("How did Hobson argue"), find("When did the Spanish and Portuguese colonies"), find("What is the original meaning of the word Norman"), find("What year did King Sigismund")];

/** Lab: one question's terms, weights and BM25 ranking, with k1 and b live; or type your own query. */
export function TermsLab() {
  const [qi, setQi] = useState(BM25_FEATURED[0]!);
  const [own, setOwn] = useState("");
  const [k1, setK1] = useState(BM25.k1);
  const [b, setB] = useState(BM25.b);
  const q = QUERIES[qi]!;
  const text = own.trim() || q.q;
  const scores = useMemo(() => bm25Scores(text, k1, b), [text, k1, b]);
  const top = rankOrder(scores).slice(0, 5);
  const terms = queryTerms(text);
  const termRows = terms.map((t) => [t, df(t), f2(idf(t)), ...top.slice(0, 2).map((d) => `${tfOf(t, d)} → ${f2(idf(t) * tfPart(tfOf(t, d), DOC_LEN[d]!, k1, b))}`)]);
  const goldRank = own.trim() ? null : rankOf(scores, q.gold);
  return (
    <Panel title="BM25 for one question (343 paragraphs, live)">
      <Pick label="Question" value={String(qi)} options={BM25_FEATURED.map((j) => ({ value: String(j), label: QUERIES[j]!.q }))} onChange={(v) => { setQi(Number(v)); setOwn(""); }} />
      <label className="mt-2 block text-sm">
        <span className="text-slate-300">Or type your own query</span>
        <input aria-label="Your own query" value={own} onChange={(e) => setOwn(e.target.value)} placeholder="e.g. capital of Poland" className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-sm text-slate-200" />
      </label>
      <div className="mt-2 grid grid-cols-2 gap-3">
        <Slider label="k1 (tf saturation)" value={k1} min={0} max={5} step={0.1} onChange={setK1} format={f2} />
        <Slider label="b (length normalisation)" value={b} min={0} max={1} step={0.05} onChange={setB} format={f2} />
      </div>
      <DataTable label="Query terms" head={["term", "paragraphs with it", "idf", `tf → weight in #1 ${top[0] !== undefined ? docName(top[0]) : ""}`, `tf → weight in #2 ${top[1] !== undefined ? docName(top[1]) : ""}`]} rows={termRows} />
      <DataTable
        label="Top 5"
        head={["rank", "paragraph", "length", "BM25"]}
        rows={top.map((d, r) => [r + 1, docName(d) + (!own.trim() && d === q.gold ? " (gold)" : ""), DOC_LEN[d]!, f2(scores[d]!)])}
        active={goldRank !== null && goldRank <= 5 ? goldRank - 1 : undefined}
      />
      <Status>
        {goldRank === null
          ? `${terms.length} query term${terms.length === 1 ? "" : "s"} after stop words; ${terms.filter((t) => df(t) === 0).length} appear in no paragraph and can't match anything.`
          : `Gold paragraph (${docName(q.gold)}): rank ${goldRank} with BM25, rank ${q.goldRank} with lesson 1's word overlap.`}
      </Status>
      <Note>Average paragraph length: {AVGDL.toFixed(1)} words after stop words. A word in no paragraph gets the highest idf and still adds nothing.</Note>
    </Panel>
  );
}

const W = 260, H = 110;
function Curve({ label, points, yMax, yMin = 0, xLabel }: { label: string; points: [number, number][]; yMax: number; yMin?: number; xLabel: string }) {
  const xs = points.map((p) => p[0]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const sx = (x: number) => ((x - x0) / (x1 - x0 || 1)) * W;
  const sy = (y: number) => H - ((y - yMin) / (yMax - yMin || 1)) * H;
  return (
    <figure className="mt-2">
      <svg role="img" aria-label={label} viewBox={`-4 -4 ${W + 8} ${H + 8}`} className="w-full">
        {yMin < 0 && <line x1={0} x2={W} y1={sy(0)} y2={sy(0)} stroke="#475569" strokeDasharray="3 3" />}
        <polyline fill="none" stroke="#38bdf8" strokeWidth={2} points={points.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")} />
      </svg>
      <figcaption className="text-[11px] text-slate-500">{label}: {xLabel}</figcaption>
    </figure>
  );
}

/** Lab: how the tf part saturates (k1) and shrinks for long paragraphs (b); and the two idf formulas. */
export function CurvesLab() {
  const [k1, setK1] = useState(BM25.k1);
  const [b, setB] = useState(BM25.b);
  const [len, setLen] = useState(Math.round(AVGDL));
  const tfs = Array.from({ length: 10 }, (_, i) => i + 1);
  const curve = tfs.map((tf) => [tf, tfPart(tf, len, k1, b)] as [number, number]);
  const dfs = Array.from({ length: 35 }, (_, i) => 1 + i * 10);
  const at = (tf: number) => tfPart(tf, len, k1, b);
  return (
    <Panel title="Saturation, length and idf">
      <div className="grid grid-cols-3 gap-3">
        <Slider label="k1" value={k1} min={0} max={5} step={0.1} onChange={setK1} format={f2} />
        <Slider label="b" value={b} min={0} max={1} step={0.05} onChange={setB} format={f2} />
        <Slider label="Paragraph length" value={len} min={10} max={300} onChange={(v) => setLen(Math.round(v))} hint={`average ${AVGDL.toFixed(1)}`} />
      </div>
      <Curve label="tf part against term frequency" points={curve} yMax={Math.max(k1 + 1, ...curve.map((p) => p[1]))} xLabel="tf = 1 … 10" />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="tf = 1" value={f2(at(1))} />
        <Stat label="tf = 2" value={f2(at(2))} sub={`×${f2(at(2) / at(1))} of tf 1`} />
        <Stat label="tf = 10" value={f2(at(10))} sub={`ceiling k1 + 1 = ${f2(k1 + 1)}`} />
      </div>
      <Curve label="idf against document frequency: Lucene (never below 0)" points={dfs.map((d) => [d, Math.log(1 + (N_DOCS - d + 0.5) / (d + 0.5))])} yMax={6.6} yMin={-6.6} xLabel="df = 1 … 341" />
      <Curve label="idf against document frequency: Robertson–Spärck Jones (negative past half)" points={dfs.map((d) => [d, idfRobertson(d)])} yMax={6.6} yMin={-6.6} xLabel="df = 1 … 341" />
      <Status>
        With k1 = {f2(k1)} a second occurrence adds {f2(at(2) - at(1))} and a tenth adds {f2(at(10) - at(9))}. A {len}-word paragraph with b = {f2(b)} scores tf 1 as {f2(at(1))}{len > AVGDL ? " (less than in an average one)" : len < AVGDL ? " (more than in an average one)" : ""}.
      </Status>
      <Note>k1 = 0 ignores repeats entirely: any occurrence is worth 1. b = 0 ignores length; b = 1 divides fully by length ÷ average.</Note>
    </Panel>
  );
}

type Half = "A" | "B" | "all";

/** Lab: MRR over the recorded k1 × b grid, on half A, half B or all questions. */
export function GridLab() {
  const [half, setHalf] = useState<Half>("A");
  const n = half === "all" ? 500 : 250;
  const bestA = BM25.grid.reduce((a, g) => (g.A.rr > a.A.rr ? g : a));
  const best = BM25.grid.reduce((a, g) => (g[half].rr > a[half].rr ? g : a));
  const vals = BM25.grid.map((g) => g[half].rr / n);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const def = cell(BM25.k1, BM25.b);
  return (
    <Panel title="MRR over k1 × b (recorded, 50 settings)">
      <Segmented label="Questions" value={half} options={[{ value: "A", label: "half A (tune)" }, { value: "B", label: "half B (report)" }, { value: "all", label: "all 500" }]} onChange={setHalf} />
      <div className="mt-3 overflow-x-auto">
        <table aria-label="MRR grid" className="text-center text-[11px]">
          <thead>
            <tr>
              <th className="px-1 font-normal text-slate-500">k1 \ b</th>
              {BM25.BS.map((b) => <th key={b} className="px-1 font-normal text-slate-400">{b}</th>)}
            </tr>
          </thead>
          <tbody>
            {BM25.K1S.map((k1) => (
              <tr key={k1}>
                <th className="px-1 font-normal text-slate-400">{k1}</th>
                {BM25.BS.map((b) => {
                  const g = cell(k1, b), v = g[half].rr / n, t = (v - lo) / (hi - lo || 1);
                  return (
                    <td key={b} className={`px-2 py-1 font-mono ${g === bestA ? "ring-1 ring-amber-400" : ""} ${g === def ? "underline" : ""}`} style={{ background: `rgba(56, 189, 248, ${0.08 + 0.6 * t})` }}>
                      {f3(v)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Status>
        Best on {half === "all" ? "all 500" : `half ${half}`}: k1 = {best.k1}, b = {best.b} (MRR {f3(best[half].rr / n)}). Chosen on half A, k1 = {bestA.k1}, b = {bestA.b} scores {f3(bestA.B.rr / 250)} on half B; the defaults score {f3(def.B.rr / 250)} there.
      </Status>
      <Note>Amber ring: best on half A. Underlined: the defaults k1 = 1.2, b = 0.75. Colour is scaled to this view's range ({f3(lo)}–{f3(hi)}). Every row with k1 = 0 is identical: without tf there's nothing for b to normalise.</Note>
    </Panel>
  );
}
