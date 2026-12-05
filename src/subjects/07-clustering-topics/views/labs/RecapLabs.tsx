/** Concept labs for Module 07, lesson 9 (the whole pipeline). Swaps and outlier strategies are recorded BERTopic runs
 *  over five seeds; the held-back queries are assigned live by topic embeddings beside BERTopic's recorded transform. */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { IDS, M07, type OutlierStrategy, type SwapName } from "../../data/lesson";
import { freshByCentroid, majorityMatch, nearestTopic, spread, storedVectors, verdict } from "../../data/recap";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
export const SWAPS: { value: SwapName; label: string }[] = [
  { value: "default", label: "BERTopic's defaults (MiniLM → UMAP → HDBSCAN)" },
  { value: "bge_small", label: "embedder: bge-small-en-v1.5" },
  { value: "mpnet", label: "embedder: all-mpnet-base-v2" },
  { value: "pca5", label: "reduction: PCA to 5 dimensions" },
  { value: "no_reduction", label: "reduction: none (HDBSCAN on 384-D)" },
  { value: "kmeans18", label: "clustering: k-means, k = 18" },
];
const topicLabel = (t: number) => (t === -1 ? "noise" : `${t} (${M07.topics.majority[String(t)]!.intent})`);

/** Lab: one block swapped, five seeds each, compared with the defaults. */
export function SwapsLab() {
  const [s, setS] = useState<SwapName>("bge_small");
  const run = M07.pipeline_swaps[s];
  const base = M07.pipeline_swaps.default.rows.map((r) => r.ari);
  const ari = run.rows.map((r) => r.ari);
  const sp = spread(ari);
  const v = s === "default" ? null : verdict(ari, base);
  const label = SWAPS.find((x) => x.value === s)!.label;
  return (
    <Panel title="Swap one block, run five seeds (recorded, BERTopic)">
      <Pick label="Pipeline" value={s} options={SWAPS} onChange={(x) => setS(x as SwapName)} />
      <DataTable
        label="Runs"
        head={["seed", "topics", "noise", "ARI", "NPMI", "held-back queries matched"]}
        rows={run.rows.map((r) => [r.seed, r.clusters, pct(r.noise), f3(r.ari), f3(r.npmi), pct(r.fresh_match)])}
      />
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="ARI, five seeds" value={f3(sp.mean)} sub={`${f3(sp.min)}–${f3(sp.max)}`} />
        <Stat label="held-back matched" value={pct(run.summary.fresh_match.mean)} sub="mean over seeds" />
        <Stat label="against the defaults" value={v ?? "—"} tone={v === "better" ? "good" : v === "worse" ? "bad" : "neutral"} sub="every seed beats every seed?" />
      </div>
      <Status>
        {label}: ARI {f3(sp.mean)} on average ({f3(sp.min)}–{f3(sp.max)}), {run.summary.clusters.mean.toFixed(1)} topics, {pct(run.summary.noise.mean)} noise
        {v ? `; against the defaults (${f3(spread(base).mean)}): ${v}.` : "."}
      </Status>
      <Note>Seeds 0–4 set UMAP&apos;s (or PCA&apos;s, or k-means&apos;) random_state. &ldquo;Held-back matched&rdquo; is the share of the 180 queries the fitted model never saw that transform() puts in a topic whose majority is their intent.</Note>
    </Panel>
  );
}

const STRATS: OutlierStrategy[] = ["c-tf-idf", "embeddings", "distributions"];

/** Lab: the default run's noise queries and where each reduce_outliers strategy puts them. */
export function OutliersLab() {
  const [which, setWhich] = useState<"default" | "leaf5">("default");
  const o = M07.outliers[which];
  const noise = M07.topics.assign.flatMap((t, i) => (t === -1 ? [i] : []));
  const after = M07.outliers.default.after;
  const live = useMemo(() => noise.map((i) => nearestTopic(storedVectors()[i]!, M07.topics.assign)), [noise]);
  const right = noise.filter((i) => STRATS.every((s) => M07.topics.majority[String(after[s].labels![i])]?.intent === IDS[M07.y[i]!])).length;
  return (
    <Panel title="Reassigning outliers (recorded, BERTopic's reduce_outliers)">
      <DataTable
        label="Noise queries in the default run"
        head={["query", "intent", ...STRATS.map((s) => `${s} →`), "embeddings, in your browser"]}
        rows={noise.map((i, k) => [M07.texts[i]!, IDS[M07.y[i]!]!, ...STRATS.map((s) => topicLabel(after[s].labels![i]!)), `${topicLabel(live[k]!.topic)} · ${f3(live[k]!.sim)}`])}
      />
      <div className="mt-3">
        <Pick label="Run" value={which} options={[{ value: "default", label: "default (min_cluster_size 10, EOM): 0.9% noise" }, { value: "leaf5", label: "leaf, min_cluster_size 5: 19.4% noise" }]} onChange={(x) => setWhich(x as "default" | "leaf5")} />
      </div>
      <DataTable
        label="Scores before and after"
        head={["", "noise", "ARI", "purity"]}
        rows={[["before", pct(o.before.noise), f3(o.before.ari), f3(o.before.purity)], ...STRATS.map((s) => [`after ${s}`, pct(o.after[s].noise), f3(o.after[s].ari), f3(o.after[s].purity)])]}
      />
      <Status>
        {which === "default" ? "Default run" : "Leaf run, min_cluster_size 5"}: ARI {f3(o.before.ari)} before, {STRATS.map((s) => `${f3(o.after[s].ari)} (${s})`).join(", ")} after. In the default run all three strategies put {right} of the {noise.length} noise queries in a topic of their own intent.
      </Status>
      <Note>Purity counts a topic&apos;s queries whose intent is its majority; noise counts as wrong, so reassigning can only raise it. The browser column recomputes the embeddings strategy from the stored vectors.</Note>
    </Panel>
  );
}

/** Lab: one held-back query, BERTopic's transform() beside the topic-embedding shortcut. */
export function FreshLab() {
  const [k, setK] = useState(0);
  const byCentroid = useMemo(() => freshByCentroid(), []);
  const F = M07.fresh;
  const bt = F.assigned[k]!, ce = byCentroid[k]!;
  const name = (t: number) => (t === -1 ? "noise" : M07.names.byTopic[String(t)]!.both);
  const ok = (t: number) => t !== -1 && M07.topics.majority[String(t)]!.intent === IDS[F.y[k]!];
  const agree = byCentroid.filter((t, i) => t === F.assigned[i]).length;
  return (
    <Panel title="New queries into fitted topics">
      <Slider label="Held-back query" value={k} min={0} max={F.texts.length - 1} onChange={(v) => setK(Math.round(v))} format={(i) => `#${i}`} hint={`“${F.texts[k]}” (${IDS[F.y[k]!]})`} />
      <DataTable
        label="Assignments"
        head={["route", "topic", "gemma4:12b's name", "matches the intent"]}
        rows={[
          ["transform(): UMAP, then HDBSCAN's approximate_predict (recorded)", topicLabel(bt), name(bt), ok(bt) ? "yes" : "no"],
          ["nearest topic embedding (in your browser)", topicLabel(ce), name(ce), ok(ce) ? "yes" : "no"],
        ]}
      />
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="transform() matched" value={pct(F.majority_match)} sub={`${pct(F.outlier_share)} left as noise`} />
        <Stat label="nearest topic matched" value={pct(majorityMatch(byCentroid))} sub="never noise" />
        <Stat label="same topic" value={`${agree} of ${F.texts.length}`} />
      </div>
      <Status>
        Query #{k} ({IDS[F.y[k]!]}): transform() → {topicLabel(bt)}, nearest topic embedding → {topicLabel(ce)}. Over all {F.texts.length}: {pct(F.majority_match)} and {pct(majorityMatch(byCentroid))} land in a topic of their own intent.
      </Status>
      <Note>None of these 180 queries was used to fit the topics. The topic names are the ones recorded for the default run.</Note>
    </Panel>
  );
}
