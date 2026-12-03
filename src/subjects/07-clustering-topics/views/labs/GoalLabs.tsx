/** Concept labs for Module 07, lesson 1 (what makes a good clustering). Every score is recorded (data/lesson.json). */
import { useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { IDS, KMEANS, M07, Y, contingency, type Score } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const B = M07.baselines;
const FIXED: Record<string, { label: string; s: Pick<Score, "clusters" | "purity" | "ari" | "ami"> }> = {
  one: { label: "Everything in one cluster", s: B.one_cluster },
  random: { label: "Random, 18 clusters (mean of 20)", s: { clusters: 18, purity: B.random18.purity.mean, ari: B.random18.ari.mean, ami: B.random18.ami.mean } },
  themes: { label: "The 6 broad themes", s: B.themes_as_clusters },
  bertopic: { label: "BERTopic defaults", s: M07.topics.score },
  singletons: { label: "Every query alone (540 clusters)", s: B.singletons },
};
const OPTIONS = [{ value: "kmeans", label: "k-means (choose k)" }, ...Object.entries(FIXED).map(([value, f]) => ({ value, label: f.label }))];
const f3 = (x: number) => x.toFixed(3);

/** Lab: purity, ARI and AMI of any recorded grouping; k-means across k. */
export function ScoresLab() {
  const [g, setG] = useState("kmeans");
  const [ki, setKi] = useState(KMEANS.findIndex((r) => r.k === 18));
  const run = g === "kmeans" ? KMEANS[ki]! : FIXED[g]!.s;
  return (
    <Panel title="Three scores for one grouping of the 540 queries (recorded)">
      <Pick label="Grouping" value={g} options={OPTIONS} onChange={setG} />
      {g === "kmeans" && (
        <div className="mt-2">
          <Slider label="k (number of clusters)" value={ki} min={0} max={KMEANS.length - 1} onChange={(v) => setKi(Math.round(v))} format={(i) => String(KMEANS[i]!.k)} hint="Recorded runs: k = 2 to 40, then 54 and 180." />
        </div>
      )}
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="purity" value={f3(run.purity)} sub="rises with more clusters" />
        <Stat label="ARI" value={f3(run.ari)} tone={run.ari > 0.8 ? "good" : run.ari < 0.3 ? "bad" : "warn"} sub="pairs, chance removed" />
        <Stat label="AMI" value={f3(run.ami)} tone={run.ami > 0.8 ? "good" : run.ami < 0.3 ? "bad" : "warn"} sub="information, chance removed" />
      </div>
      <Status>
        {run.clusters} clusters: purity {f3(run.purity)}, ARI {f3(run.ari)}, AMI {f3(run.ami)}.
        {run.purity - run.ari > 0.4 ? " Purity looks great but ARI doesn't: the intents were cut into pieces." : ""}
      </Status>
      <Note>All scores compare against the 18 intents, which the clustering never saw. 1 = identical grouping; ARI and AMI ≈ 0 for chance.</Note>
    </Panel>
  );
}

/** Lab: the contingency table of the default BERTopic run, one row per topic. */
export function TableLab() {
  const { ids, table } = contingency(M07.topics.assign);
  const noise = M07.topics.assign.filter((c) => c === -1).length;
  const rows = ids.map((c, r) => {
    const row = table[r]!;
    const parts = row.map((n, j) => [n, j] as const).filter(([n]) => n > 0).sort((a, b) => b[0] - a[0]);
    return [`topic ${c}`, row.reduce((a, b) => a + b, 0), parts.map(([n, j]) => `${IDS[j]} ${n}`).join(", ")];
  });
  const mixed = rows.filter((r) => String(r[2]).includes(",")).length;
  const split = IDS.filter((_, j) => table.filter((r) => r[j]! > 0).length > 1);
  return (
    <Panel title="Which intents ended up in which topic (BERTopic defaults)">
      <DataTable label="Contingency table" head={["topic", "size", "true intents inside (count)"]} rows={rows} />
      <Status>
        {mixed} of {ids.length} topics hold more than one intent; {split.length} intents are spread over two or more topics ({split.join(", ")}); {noise} queries are outliers.
      </Status>
      <Note>Read a mixed row: is it a mistake, or a coarser grouping someone could still use?</Note>
    </Panel>
  );
}

/** Lab: k-means silhouette (no labels needed) against ARI (needs labels). */
export function SilhouetteLab() {
  const rows = KMEANS.filter((r) => "silhouette" in r) as (Score & { k: number; silhouette: number })[];
  const bestSil = rows.reduce((a, b) => (b.silhouette > a.silhouette ? b : a));
  const bestAri = rows.reduce((a, b) => (b.ari > a.ari ? b : a));
  const [i, setI] = useState(rows.indexOf(bestSil));
  const r = rows[i]!;
  return (
    <Panel title="Silhouette vs ARI for k-means, k = 2 to 40 (recorded)">
      <Slider label="k" value={i} min={0} max={rows.length - 1} onChange={(v) => setI(Math.round(v))} format={(j) => String(rows[j]!.k)} />
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="silhouette (cosine)" value={f3(r.silhouette)} tone={r === bestSil ? "good" : "neutral"} sub="needs no labels" />
        <Stat label="ARI" value={f3(r.ari)} tone={r === bestAri ? "good" : "neutral"} sub="needs the labels" />
      </div>
      <div className="mt-3 space-y-1" aria-hidden>
        {rows.map((row, j) => (
          <div key={row.k} className={`flex items-center gap-2 text-[11px] ${j === i ? "text-slate-100" : "text-slate-500"}`}>
            <span className="w-6 text-right font-mono">{row.k}</span>
            <span className="h-1.5 rounded bg-sky-400/70" style={{ width: `${row.silhouette * 240}px` }} />
            <span className="h-1.5 rounded bg-emerald-400/70" style={{ width: `${row.ari * 120}px` }} />
          </div>
        ))}
      </div>
      <Status>
        Best silhouette at k = {bestSil.k} ({f3(bestSil.silhouette)}); best ARI at k = {bestAri.k} ({f3(bestAri.ari)}). The true intents themselves score a silhouette of {f3(B.silhouette_truth)}.
      </Status>
      <Note>Blue: silhouette. Green: ARI. There are {IDS.length} intents and {Y.length} queries.</Note>
    </Panel>
  );
}
