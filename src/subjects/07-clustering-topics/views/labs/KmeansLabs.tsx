/** Concept labs for Module 07, lesson 3 (k-means). The iteration lab runs Lloyd's algorithm live on the stored
 *  MiniLM vectors; the k sweep and the k = 18 run's distances are recorded (data/lesson.json). */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { runKmeans, type Start } from "../../data/kmeans";
import { IDS, M07, Y } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const f1 = (x: number) => x.toFixed(1);
const STARTS = [
  { value: "random", label: "18 random queries" },
  { value: "kmeans++", label: "k-means++" },
  { value: "greedy", label: "greedy k-means++ (4 candidates)" },
];

/** Lab: Lloyd's iterations from a chosen start; inertia only falls, ARI follows. */
export function StepsLab() {
  const [start, setStart] = useState<Start>("random");
  const [seed, setSeed] = useState(0);
  const steps = useMemo(() => runKmeans(start, seed), [start, seed]);
  const [at, setAt] = useState<number | null>(null);
  const i = Math.min(at ?? steps.length - 1, steps.length - 1);
  const s = steps[i]!;
  const last = steps[steps.length - 1]!;
  const top = steps[0]!.inertia;
  return (
    <Panel title="Lloyd's algorithm on the 540 queries, k = 18 (runs in your browser)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Start" value={start} options={STARTS} onChange={(v) => { setStart(v as Start); setAt(null); }} />
        <Slider label="Seed" value={seed} min={0} max={19} onChange={(v) => { setSeed(Math.round(v)); setAt(null); }} format={String} />
      </div>
      <div className="mt-2">
        <Slider label="Iteration" value={i} min={0} max={steps.length - 1} onChange={(v) => setAt(Math.round(v))} format={(j) => `${j} of ${steps.length - 1}`} hint="0 is the start: every query joins its nearest starting centre." />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="inertia" value={f1(s.inertia)} sub="sum of squared distances" />
        <Stat label="queries moved" value={String(i === 0 ? "—" : s.moved)} sub="this iteration" />
        <Stat label="ARI" value={f3(s.ari)} tone={s.ari > 0.8 ? "good" : s.ari < 0.6 ? "bad" : "warn"} sub="against the hidden intents" />
      </div>
      <div className="mt-3 flex h-20 items-end gap-1" aria-hidden>
        {steps.map((r, j) => (
          <div key={j} className={`flex-1 rounded-t ${j === i ? "bg-sky-300" : "bg-sky-400/40"}`} style={{ height: `${(r.inertia / top) * 100}%` }} />
        ))}
      </div>
      <Status>
        Iteration {i}: inertia {f1(s.inertia)}, ARI {f3(s.ari)}. This run converges after {last.iteration} iterations at inertia {f1(last.inertia)} and ARI {f3(last.ari)}.
      </Status>
      <Note>Bars: inertia per iteration. It can only fall. Change the seed to see different starts end in different places.</Note>
    </Panel>
  );
}

/** Lab: the recorded k sweep: inertia and its drop, silhouette, ARI. */
export function ChooseKLab() {
  const rows = M07.kmeans_sweep;
  const [i, setI] = useState(rows.findIndex((r) => r.k === 18));
  const r = rows[i]!;
  const drop = i > 0 ? rows[i - 1]!.inertia - r.inertia : null;
  const bestSil = rows.reduce((a, b) => (b.silhouette > a.silhouette ? b : a));
  const bestAri = rows.reduce((a, b) => (b.ari > a.ari ? b : a));
  const maxDrop = Math.max(...rows.slice(1).map((x, j) => rows[j]!.inertia - x.inertia));
  return (
    <Panel title="Choosing k: three signals across k = 2 to 40 (recorded)">
      <Slider label="k" value={i} min={0} max={rows.length - 1} onChange={(v) => setI(Math.round(v))} format={(j) => String(rows[j]!.k)} />
      <div className="mt-3 grid grid-cols-4 gap-2">
        <Stat label="inertia" value={f1(r.inertia)} sub={drop === null ? "first k" : `−${f1(drop)} from k = ${rows[i - 1]!.k}`} />
        <Stat label="silhouette" value={f3(r.silhouette)} tone={r === bestSil ? "good" : "neutral"} sub="no labels" />
        <Stat label="ARI" value={f3(r.ari)} tone={r === bestAri ? "good" : "neutral"} sub="needs labels" />
        <Stat label="purity" value={f3(r.purity)} sub="only rises" />
      </div>
      <div className="mt-3 flex h-16 items-end gap-1" aria-hidden>
        {rows.slice(1).map((x, j) => (
          <div key={x.k} className={`flex-1 rounded-t ${j + 1 === i ? "bg-amber-300" : "bg-amber-400/40"}`} style={{ height: `${((rows[j]!.inertia - x.inertia) / maxDrop) * 100}%` }} />
        ))}
      </div>
      <Status>
        k = {r.k}: inertia {f1(r.inertia)}{drop === null ? "" : ` (down ${f1(drop)})`}, silhouette {f3(r.silhouette)}, ARI {f3(r.ari)}. Best silhouette at k = {bestSil.k}, best ARI at k = {bestAri.k}.
      </Status>
      <Note>Bars: how much inertia falls from the previous k (the &quot;elbow&quot; is where they stop shrinking quickly). There are {IDS.length} real intents.</Note>
    </Panel>
  );
}

/** Lab: one recorded k = 18 run; members of a cluster sorted from farthest to nearest their centre. */
export function FarLab() {
  const K = M07.kmeans18;
  const main = useMemo(
    () => Array.from({ length: 18 }, (_, c) => {
      const counts = new Array<number>(IDS.length).fill(0);
      K.assign.forEach((a, i) => { if (a === c) counts[Y[i]!]! += 1; });
      return counts.indexOf(Math.max(...counts));
    }),
    [K],
  );
  const order = useMemo(() => K.dist.map((d, i) => [d, i] as const).sort((a, b) => b[0] - a[0]), [K]);
  const [c, setC] = useState(K.assign[order[0]![1]]!);
  const members = order.filter(([, i]) => K.assign[i] === c);
  const median = [...K.dist].sort((a, b) => a - b)[Math.floor(K.dist.length / 2)]!;
  const fresh = K.fresh_assign.filter((a, j) => main[a] === M07.fresh.y[j]).length / K.fresh_assign.length;
  const options = main.map((m, k) => ({ value: String(k), label: `cluster ${k}: mostly ${IDS[m]}` }));
  return (
    <Panel title="Every query gets a cluster: k = 18, farthest from the centre first (recorded)">
      <Pick label="Cluster" value={String(c)} options={options} onChange={(v) => setC(Number(v))} />
      <DataTable
        label="Cluster members"
        head={["distance", "intent", "query"]}
        rows={members.slice(0, 8).map(([d, i]) => [f3(d), `${Y[i] === main[c] ? "✓" : "✗"}\u00a0${IDS[Y[i]!]}`, M07.texts[i]!])}
      />
      <Status>
        Cluster {c} ({members.length} queries, mostly {IDS[main[c]!]}): farthest member at distance {f3(members[0]![0])}; the median over all 540 queries is {f3(median)}. Assigned to the nearest centre, {(fresh * 100).toFixed(1)}% of the 180 held-back queries land in a cluster whose main intent is theirs.
      </Status>
      <Note>k-means has no &quot;doesn&apos;t fit&quot; answer: even a query like &quot;{M07.texts[order[0]![1]]}&quot; is placed in a cluster.</Note>
    </Panel>
  );
}
