/** Concept labs for Module 07, lesson 5 (UMAP). The graph lab computes UMAP's weights live on the stored MiniLM
 *  vectors; the map lab runs umap-js and HDBSCAN in the browser; the settings lab shows the recorded sweep. */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { edges, knnGraph, liveUmap, type LiveRun } from "../../data/umapGraph";
import { IDS, M07, Y } from "../../data/lesson";
import { Scatter } from "../Scatter";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const K = [5, 15, 30, 50];
const MD = [0, 0.1, 0.5];
const colour = (c: number) => (c < 0 ? "#64748b" : `hsl(${(c * 137.5) % 360} 70% 60%)`);

/** Lab: one query's row of the fuzzy graph: rho, sigma, both directed weights and their union. */
export function GraphLab() {
  const [q, setQ] = useState(13);
  const [ki, setKi] = useState(1);
  const k = K[ki]!;
  const rows = useMemo(() => edges(q, k), [q, k]);
  const g = knnGraph(k);
  const oneWay = rows.filter((e) => e.back === 0).length;
  const mark = (j: number) => `${Y[j] === Y[q] ? "✓" : "✗"} ${IDS[Y[j]!]}`;
  return (
    <Panel title="One row of UMAP's graph (computed in your browser)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Slider label="Query" value={q} min={0} max={M07.y.length - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} hint={`“${M07.texts[q]}” (${IDS[Y[q]!]})`} />
        <Slider label="n_neighbors" value={ki} min={0} max={K.length - 1} onChange={(v) => setKi(Math.round(v))} format={(j) => String(K[j])} />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="ρ" value={f3(g.rho[q]!)} sub="distance to the nearest other query" />
        <Stat label="σ" value={f3(g.sigma[q]!)} sub={`weights add to log₂ ${k} = ${Math.log2(k).toFixed(3)}`} />
        <Stat label="one-way edges" value={`${oneWay} of ${rows.length}`} tone={oneWay > rows.length / 2 ? "warn" : "neutral"} sub="this query isn't in their list" />
      </div>
      <DataTable
        label="Graph edges"
        head={["#", "intent", "cosine distance", "weight →", "weight ←", "union"]}
        rows={rows.slice(0, 15).map((e, r) => [r + 1, mark(e.j), f3(e.d), f3(e.out), f3(e.back), f3(e.union)])}
      />
      <Status>
        Query #{q}: ρ = {f3(g.rho[q]!)}, σ = {f3(g.sigma[q]!)}. Its nearest neighbour gets weight 1; {oneWay} of its {rows.length} edges run one way only, and the union a + b − ab keeps them all.
      </Status>
      <Note>weight → is exp(−(d − ρ)/σ) with this query&apos;s ρ and σ; weight ← uses the neighbour&apos;s own ρ and σ, and is 0 when this query isn&apos;t among its {k - 1} nearest. Only the first 15 edges are listed.</Note>
    </Panel>
  );
}

/** Lab: run UMAP to 2-D in the browser with your settings, then HDBSCAN; colour by hidden intent or by cluster. */
export function MapLab() {
  const [nn, setNn] = useState(1);
  const [md, setMd] = useState(0);
  const [seed, setSeed] = useState(0);
  const [by, setBy] = useState("intent");
  const [run, setRun] = useState<LiveRun | null>(null);
  const [busy, setBusy] = useState(false);
  const go = () => {
    setBusy(true);
    setTimeout(() => {
      setRun(liveUmap(K[nn]!, MD[md]!, seed));
      setBusy(false);
    }, 0);
  };
  const docs = useMemo(() => M07.texts.map((text, i) => ({ id: String(i), text, theme: IDS[Y[i]!]! })), []);
  return (
    <Panel title="Your own UMAP map, then HDBSCAN (umap-js, in your browser)">
      <div className="grid gap-2 sm:grid-cols-3">
        <Slider label="n_neighbors" value={nn} min={0} max={K.length - 1} onChange={(v) => setNn(Math.round(v))} format={(j) => String(K[j])} />
        <Slider label="min_dist" value={md} min={0} max={MD.length - 1} onChange={(v) => setMd(Math.round(v))} format={(j) => String(MD[j])} />
        <Slider label="Seed" value={seed} min={0} max={4} onChange={(v) => setSeed(Math.round(v))} format={String} />
      </div>
      <div className="mt-2 flex items-end gap-2">
        <button type="button" onClick={go} disabled={busy} className="rounded-md border border-sky-400/60 px-3 py-1 text-sm text-sky-200 hover:bg-sky-500/10 disabled:opacity-50">
          {busy ? "Running…" : "Run UMAP + HDBSCAN"}
        </button>
        <div className="flex-1">
          <Pick label="Colour by" value={by} options={[{ value: "intent", label: "hidden intent" }, { value: "cluster", label: "HDBSCAN cluster (grey = noise)" }]} onChange={setBy} />
        </div>
      </div>
      {run && (
        <>
          <div className="mt-3">
            <Scatter xy={run.xy} docs={docs} color={(i) => colour(by === "intent" ? Y[i]! : run.labels[i]!)} size={() => 3} />
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2">
            <Stat label="clusters" value={String(run.clusters)} sub="18 real intents" />
            <Stat label="noise" value={pct(run.noise)} />
            <Stat label="ARI" value={f3(run.ari)} tone={run.ari > 0.85 ? "good" : run.ari < 0.6 ? "bad" : "warn"} sub="against the hidden intents" />
          </div>
        </>
      )}
      <Status>
        {run
          ? `n_neighbors ${K[nn]}, min_dist ${MD[md]}, seed ${seed}: HDBSCAN finds ${run.clusters} clusters with ${pct(run.noise)} noise, ARI ${f3(run.ari)}.`
          : "Choose settings and press Run (about a second)."}
      </Status>
      <Note>umap-js is a different implementation from umap-learn (approximate neighbours, its own random numbers), so its scores differ from the recorded ones; the trends are what to compare.</Note>
    </Panel>
  );
}

/** Lab: the recorded settings sweep: trustworthiness and HDBSCAN's result for seed 42, and five seeds where recorded. */
export function SettingsLab() {
  const [nn, setNn] = useState(1);
  const [md, setMd] = useState(0);
  const [nc, setNc] = useState(1);
  const NC = [2, 5, 10];
  const g = M07.umap_grid.find((r) => r.n_neighbors === K[nn] && r.min_dist === MD[md] && r.n_components === NC[nc])!;
  const s = M07.umap_seed_spread.find((r) => r.n_neighbors === g.n_neighbors && r.min_dist === g.min_dist && r.n_components === g.n_components);
  const trusts = M07.umap_grid.map((r) => r.trust10);
  return (
    <Panel title="UMAP settings, scored two ways (recorded, umap-learn)">
      <div className="grid gap-2 sm:grid-cols-3">
        <Slider label="n_neighbors" value={nn} min={0} max={K.length - 1} onChange={(v) => setNn(Math.round(v))} format={(j) => String(K[j])} />
        <Slider label="min_dist" value={md} min={0} max={MD.length - 1} onChange={(v) => setMd(Math.round(v))} format={(j) => String(MD[j])} />
        <Slider label="n_components" value={nc} min={0} max={NC.length - 1} onChange={(v) => setNc(Math.round(v))} format={(j) => String(NC[j])} />
      </div>
      <div className="mt-3 grid grid-cols-4 gap-2">
        <Stat label="trustworthiness" value={g.trust10.toFixed(4)} sub={`all 36: ${Math.min(...trusts).toFixed(3)}–${Math.max(...trusts).toFixed(3)}`} />
        <Stat label="clusters" value={String(g.clusters)} sub={`${pct(g.noise)} noise`} />
        <Stat label="ARI, seed 42" value={f3(g.ari)} tone={g.ari > 0.85 ? "good" : g.ari < 0.7 ? "bad" : "warn"} />
        <Stat label="ARI, seeds 0–4" value={s ? f3(s.ari.mean) : "—"} sub={s ? `${f3(s.ari.min)}–${f3(s.ari.max)}` : "not recorded"} />
      </div>
      <Status>
        n_neighbors {g.n_neighbors}, min_dist {g.min_dist}, {g.n_components} dimensions: trustworthiness {g.trust10.toFixed(4)}; HDBSCAN finds {g.clusters} clusters with {pct(g.noise)} noise, ARI {f3(g.ari)} with seed 42{s ? `, ${f3(s.ari.mean)} on average over seeds 0–4 (${f3(s.ari.min)}–${f3(s.ari.max)})` : ""}.
      </Status>
      <Note>All 36 settings were run with seed 42; the five-seed column exists for the eight settings in the worked table. Random 5-D points would score trustworthiness 0.507.</Note>
    </Panel>
  );
}
