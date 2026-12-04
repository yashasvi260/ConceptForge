/** Concept labs for Module 07, lesson 6 (HDBSCAN). All three compute live on the stored UMAP 5-D coordinates (the
 *  same numbers as the recordings); maps are drawn on the stored 2-D layout, a separate UMAP fit for display only. */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { cutRun, hdbscanRun, type Run } from "../../data/hdbscanLab";
import { IDS, M07, Y } from "../../data/lesson";
import { Scatter } from "../Scatter";
import { DataTable, Note, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const colour = (c: number) => (c < 0 ? "#64748b" : `hsl(${(c * 137.5) % 360} 70% 60%)`);
const DOCS = M07.texts.map((text, i) => ({ id: String(i), text, theme: IDS[Y[i]!]! }));
const tone = (a: number): "good" | "bad" | "warn" => (a > 0.85 ? "good" : a < 0.6 ? "bad" : "warn");

function Layout({ run }: { run: Run }) {
  return <Scatter xy={M07.layout2d} docs={DOCS} color={(i) => colour(run.labels[i]!)} size={(i) => (run.labels[i]! < 0 ? 4 : 3)} />;
}

const EPS = Array.from({ length: 27 }, (_, i) => Math.round((0.2 + i * 0.05) * 100) / 100);

/** Lab: cut the mutual-reachability tree at one height, and compare with HDBSCAN's choice across heights. */
export function CutLab() {
  const [i, setI] = useState(EPS.indexOf(0.55));
  const eps = EPS[i]!;
  const run = useMemo(() => cutRun(eps), [eps]);
  const eom = hdbscanRun(10);
  return (
    <Panel title="One cut through the tree vs HDBSCAN (computed in your browser)">
      <Slider label="Cut at mutual reachability" value={i} min={0} max={EPS.length - 1} onChange={(v) => setI(Math.round(v))} format={(j) => EPS[j]!.toFixed(2)} hint="Tree edges longer than this are removed; groups under 10 queries become noise." />
      <div className="mt-3"><Layout run={run} /></div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="clusters" value={String(run.clusters)} sub={`HDBSCAN: ${eom.clusters}`} />
        <Stat label="noise" value={pct(run.noise)} sub={`HDBSCAN: ${pct(eom.noise)}`} />
        <Stat label="ARI" value={f3(run.ari)} tone={tone(run.ari)} sub={`HDBSCAN: ${f3(eom.ari)}`} />
      </div>
      <Status>
        Cut at {eps.toFixed(2)}: {run.clusters} clusters, {pct(run.noise)} noise, ARI {f3(run.ari)}. HDBSCAN, choosing each cluster at its own height: {eom.clusters} clusters, {pct(eom.noise)} noise, ARI {f3(eom.ari)}.
      </Status>
      <Note>Grey points are noise. The map is the 2-D layout from lesson 5; the clustering itself runs in the 5-D space, so a few colours may look mixed.</Note>
    </Panel>
  );
}

const SIZES = M07.hdbscan_sweep.map((r) => r.min_cluster_size);

/** Lab: min_cluster_size, live, with the recorded five-seed mean and the leaf method alongside. */
export function SizeLab() {
  const [i, setI] = useState(SIZES.indexOf(10));
  const rec = M07.hdbscan_sweep[i]!;
  const run = useMemo(() => hdbscanRun(rec.min_cluster_size), [rec.min_cluster_size]);
  return (
    <Panel title="min_cluster_size (HDBSCAN in your browser; seeds and leaf recorded)">
      <Slider label="min_cluster_size" value={i} min={0} max={SIZES.length - 1} onChange={(v) => setI(Math.round(v))} format={(j) => String(SIZES[j])} hint="Each intent has exactly 30 queries." />
      <div className="mt-3"><Layout run={run} /></div>
      <div className="mt-3 grid grid-cols-4 gap-2">
        <Stat label="clusters" value={String(run.clusters)} sub="18 real intents" />
        <Stat label="noise" value={pct(run.noise)} />
        <Stat label="ARI" value={f3(run.ari)} tone={tone(run.ari)} sub="this UMAP (seed 42)" />
        <Stat label="ARI, 5 seeds" value={f3(rec.seeds_eom.ari.mean)} sub={`${f3(rec.seeds_eom.ari.min)}–${f3(rec.seeds_eom.ari.max)}`} />
      </div>
      <Status>
        min_cluster_size {rec.min_cluster_size}: {run.clusters} clusters, {pct(run.noise)} noise, ARI {f3(run.ari)} (mean {f3(rec.seeds_eom.ari.mean)} over five UMAP seeds). Leaf selection: {rec.leaf.clusters} clusters, {pct(rec.leaf.noise)} noise, ARI {f3(rec.leaf.ari)}.
      </Status>
      <Note>A cluster must hold at least min_cluster_size queries. Once that reaches the size of a real group, the group can only survive merged with its neighbours.</Note>
    </Panel>
  );
}

/** Lab: the queries HDBSCAN finds least typical (GLOSH), and what k-means did with them. */
export function NoiseLab() {
  const run = hdbscanRun(10);
  const main = useMemo(() => {
    const m = new Map<number, number>();
    for (const c of new Set(run.labels)) {
      if (c < 0) continue;
      const counts = new Array<number>(IDS.length).fill(0);
      run.labels.forEach((l, i) => { if (l === c) counts[Y[i]!]! += 1; });
      m.set(c, counts.indexOf(Math.max(...counts)));
    }
    return m;
  }, [run]);
  const ranked = run.glosh.map((g, i) => [g, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const order = ranked.slice(0, 10);
  const noise = run.labels.map((l, i) => (l < 0 ? i : -1)).filter((i) => i >= 0);
  const km = M07.kmeans18.assign;
  return (
    <Panel title="The least typical queries: GLOSH outlier scores (computed in your browser)">
      <DataTable
        label="Outlier scores"
        head={["GLOSH", "HDBSCAN", "intent", "query"]}
        rows={order.map(([g, i]) => [f3(g), run.labels[i]! < 0 ? "noise" : `cluster (${IDS[main.get(run.labels[i]!)!]})`, IDS[Y[i]!]!, M07.texts[i]!])}
      />
      <Status>
        {noise.length} of 540 queries are noise ({pct(run.noise)}); all {noise.length} are among the {Math.max(...noise.map((i) => ranked.findIndex(([, j]) => j === i) + 1))} highest GLOSH scores. k-means (k = 18) put them in {new Set(noise.map((i) => km[i])).size} different clusters.
      </Status>
      <Note>GLOSH = 1 − λ(point) / λ_max(its cluster): 0 for a query in the densest part of its cluster, near 1 for one that only joins it from far away.</Note>
    </Panel>
  );
}
