/** Concept labs for Module 07, lesson 2 (choosing an embedding). Neighbours and pair similarities are computed here
 *  from the stored MiniLM vectors and a TF-IDF of the texts; the four-model comparison is recorded. */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { agreementByQuery, neighbours, pairSims, rowsFor, type Method } from "../../data/embed";
import { IDS, M07, Y } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const METHODS = [
  { value: "minilm", label: "MiniLM (sentence embedding)" },
  { value: "tfidf", label: "TF-IDF (word counts)" },
];
const INTENTS = IDS.map((id, i) => ({ value: String(i), label: id }));
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const f3 = (x: number) => x.toFixed(3);

/** Lab: one query's 10 nearest neighbours by MiniLM or TF-IDF, with their intents. */
export function NeighboursLab() {
  const [intent, setIntent] = useState(IDS.indexOf("top_up_failed"));
  const [n, setN] = useState(0);
  const [method, setMethod] = useState<Method>("minilm");
  const members = useMemo(() => Y.map((c, i) => [c, i] as const).filter(([c]) => c === intent).map(([, i]) => i), [intent]);
  const q = members[Math.min(n, members.length - 1)]!;
  const nn = useMemo(() => neighbours(rowsFor(method), q), [method, q]);
  const hits = nn.filter(({ j }) => Y[j] === Y[q]).length;
  const overall = mean(agreementByQuery(method));
  const ofIntent = mean(members.map((i) => agreementByQuery(method)[i]!));
  return (
    <Panel title="The 10 nearest neighbours of one query">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Intent" value={String(intent)} options={INTENTS} onChange={(v) => { setIntent(Number(v)); setN(0); }} />
        <Pick label="Embedding" value={method} options={METHODS} onChange={(v) => setMethod(v as Method)} />
      </div>
      <div className="mt-2">
        <Slider label="Query" value={n} min={0} max={members.length - 1} onChange={(v) => setN(Math.round(v))} format={(i) => `${i + 1} of ${members.length}`} />
      </div>
      <p className="mt-2 text-sm text-slate-100">“{M07.texts[q]}”</p>
      <DataTable
        label="Nearest neighbours"
        head={["cosine", "intent", "query"]}
        rows={nn.map(({ j, sim }) => [f3(sim), `${Y[j] === Y[q] ? "✓" : "✗"}\u00a0${IDS[Y[j]!]}`, M07.texts[j]!])}
      />
      <Status>
        {hits} of 10 neighbours share the intent ({IDS[intent]}). Agreement for this intent: {f3(ofIntent)}; for all 540 queries: {f3(overall)}.
      </Status>
      <Note>Computed in your browser from the stored MiniLM vectors and a TF-IDF of the 540 texts (no stop-word list).</Note>
    </Panel>
  );
}

const BINS = 24;
const LO = -0.2;
const HI = 1;
function histogram(xs: number[]): number[] {
  const h = new Array<number>(BINS).fill(0);
  for (const x of xs) h[Math.min(BINS - 1, Math.max(0, Math.floor(((x - LO) / (HI - LO)) * BINS)))]! += 1;
  return h.map((c) => c / xs.length);
}
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;

/** Lab: cosine of every pair, same intent vs different intents, as two histograms. */
export function PairsLab() {
  const [method, setMethod] = useState<Method>("minilm");
  const { same, diff } = pairSims(method);
  const stats = useMemo(() => {
    const mid = median(same);
    return { hs: histogram(same), hd: histogram(diff), mid, above: diff.filter((s) => s >= mid).length / diff.length };
  }, [same, diff]);
  const top = Math.max(...stats.hs, ...stats.hd);
  return (
    <Panel title="Cosine similarity of all 145,530 pairs of queries">
      <Pick label="Embedding" value={method} options={METHODS} onChange={(v) => setMethod(v as Method)} />
      <div className="mt-3 flex h-32 items-end gap-px" aria-hidden>
        {stats.hs.map((s, b) => (
          <div key={b} className="flex h-full flex-1 items-end gap-px">
            <div className="flex-1 rounded-t bg-emerald-400/70" style={{ height: `${(s / top) * 100}%` }} />
            <div className="flex-1 rounded-t bg-rose-400/60" style={{ height: `${(stats.hd[b]! / top) * 100}%` }} />
          </div>
        ))}
      </div>
      <div className="flex justify-between font-mono text-[10px] text-slate-500" aria-hidden>
        <span>{LO}</span><span>0</span><span>0.5</span><span>{HI}</span>
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="same intent (mean)" value={f3(mean(same))} sub={`${same.length.toLocaleString("en")} pairs`} />
        <Stat label="different (mean)" value={f3(mean(diff))} sub={`${diff.length.toLocaleString("en")} pairs`} />
        <Stat label="different ≥ same median" value={`${(stats.above * 100).toFixed(1)}%`} sub="overlap" />
      </div>
      <Status>
        {method === "minilm" ? "MiniLM" : "TF-IDF"}: same-intent pairs average {f3(mean(same))}, different-intent pairs {f3(mean(diff))}; {(stats.above * 100).toFixed(1)}% of different-intent pairs are at least as similar as the median same-intent pair ({f3(stats.mid)}).
      </Status>
      <Note>Green: same intent. Red: different intents. Each histogram shows shares of its own pairs, so the two are comparable.</Note>
    </Panel>
  );
}

const MODELS = [
  { key: "tfidf", name: "TF-IDF" },
  { key: "minilm", name: "all-MiniLM-L6-v2" },
  { key: "mpnet", name: "all-mpnet-base-v2" },
  { key: "bge_small", name: "bge-small-en-v1.5" },
] as const;
const SCORES = [
  { value: "knn10", label: "10-NN agreement (no clustering)" },
  { value: "ari", label: "k-means ARI, k = 18 (5 seeds)" },
  { value: "ami", label: "k-means AMI, k = 18 (5 seeds)" },
];

/** Lab: the recorded comparison of four embeddings, with the seed range for the k-means scores. */
export function CompareLab() {
  const [score, setScore] = useState("knn10");
  const rows = MODELS.map(({ key, name }) => {
    const e = M07.embedders[key];
    const s = score === "knn10" ? { mean: e.knn10, min: e.knn10, max: e.knn10 } : e.kmeans18[score as "ari" | "ami"];
    return { name, dim: e.dim, ...s };
  });
  const best = rows.reduce((a, b) => (b.mean > a.mean ? b : a));
  const ranked = [...rows].sort((a, b) => b.mean - a.mean).map((r) => r.name);
  return (
    <Panel title="Four embeddings of the 540 queries (recorded)">
      <Pick label="Score" value={score} options={SCORES} onChange={setScore} />
      <div className="mt-3 space-y-2">
        {rows.map((r) => (
          <div key={r.name} className="text-xs">
            <div className="flex justify-between text-slate-300">
              <span>{r.name} <span className="text-slate-500">({r.dim} dims)</span></span>
              <span className="font-mono">{f3(r.mean)}{score !== "knn10" && <span className="text-slate-500"> ({f3(r.min)}–{f3(r.max)})</span>}</span>
            </div>
            <div className="relative mt-1 h-2 rounded bg-slate-800" aria-hidden>
              <div className={`absolute h-2 rounded ${r === best ? "bg-emerald-400/80" : "bg-sky-400/60"}`} style={{ width: `${r.mean * 100}%` }} />
              {score !== "knn10" && <div className="absolute top-0 h-2 border-x border-slate-100/70" style={{ left: `${r.min * 100}%`, width: `${(r.max - r.min) * 100}%` }} />}
            </div>
          </div>
        ))}
      </div>
      <Status>Ranking by {SCORES.find((s) => s.value === score)!.label}: {ranked.join(" > ")}.</Status>
      <Note>For k-means the bar is the mean over 5 seeds and the bracket the lowest to highest seed. A gap smaller than the bracket isn't a ranking.</Note>
    </Panel>
  );
}
