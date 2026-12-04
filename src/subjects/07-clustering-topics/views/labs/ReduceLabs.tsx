/** Concept labs for Module 07, lesson 4 (reduce). The distance lab and the neighbourhood lab compute live on the
 *  stored MiniLM vectors and the recorded UMAP 5-D coordinates; the spaces lab shows the recorded sweep (data/lesson.json). */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { nearest, spreadFor } from "../../data/reduce";
import { IDS, M07, Y, type Geometry, type Score } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const DIMS = [2, 5, 10, 20, 50, 100, 384];

/** Lab: how distances bunch up in d dimensions, for random points and for our queries. */
export function CurseLab() {
  const [data, setData] = useState("queries");
  const [di, setDi] = useState(DIMS.length - 1);
  const s = useMemo(() => spreadFor(data === "queries" ? "queries" : DIMS[di]!), [data, di]);
  const top = Math.max(...s.hist);
  const what = data === "queries" ? "our 540 queries (384-D)" : `540 random points in ${DIMS[di]}-D`;
  return (
    <Panel title="Near and far in d dimensions (computed in your browser)">
      <Pick label="Points" value={data} options={[{ value: "queries", label: "our 540 queries (MiniLM, 384-D)" }, { value: "uniform", label: "540 uniform random points" }]} onChange={setData} />
      {data === "uniform" && (
        <div className="mt-2">
          <Slider label="Dimensions" value={di} min={0} max={DIMS.length - 1} onChange={(v) => setDi(Math.round(v))} format={(j) => String(DIMS[j])} />
        </div>
      )}
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="contrast" value={f3(s.contrast)} sub="(farthest − nearest) / nearest" />
        <Stat label="10th neighbour / median" value={f3(s.coreRatio)} tone={s.coreRatio > 0.8 ? "bad" : s.coreRatio > 0.4 ? "warn" : "good"} sub="1 means neighbours are as far as anyone" />
      </div>
      <div className="mt-3 flex h-20 items-end gap-px" aria-hidden>
        {s.hist.map((h, j) => (
          <div key={j} className={`flex-1 rounded-t ${j === Math.floor((s.coreRatio / 2) * s.hist.length) ? "bg-amber-300" : "bg-sky-400/50"}`} style={{ height: `${(h / top) * 100}%` }} />
        ))}
      </div>
      <Status>
        {what}: the farthest point is on average {(1 + s.contrast).toFixed(2)} times as far away as the nearest, and the 10th nearest neighbour sits at {f3(s.coreRatio)} of the median distance between pairs.
      </Status>
      <Note>Bars: all pairwise distances divided by the median (0 to 2 across). The yellow bar marks the average 10th-neighbour distance. Random points come from your browser&apos;s generator, so they differ slightly from the worked table.</Note>
    </Panel>
  );
}

interface Row { name: string; variance: number | null; g: Geometry; hdb: Score; km: Score }
const ROWS: Row[] = [
  { name: "384-D (no reduction)", variance: null, g: M07.reduce.spaces.raw_384!, hdb: M07.before_clustering.raw_384!.hdbscan10, km: M07.before_clustering.raw_384!.kmeans18 },
  ...M07.reduce.pca_sweep.map((r) => ({ name: `PCA ${r.dims}`, variance: r.variance, g: r, hdb: r.hdbscan10, km: r.kmeans18 })),
  ...[2, 5, 10].map((k) => ({ name: `UMAP ${k}`, variance: null, g: M07.reduce.spaces[`umap_${k}`]!, hdb: M07.before_clustering[`umap_${k}`]!.hdbscan10, km: M07.before_clustering[`umap_${k}`]!.kmeans18 })),
];

/** Lab: one recorded row per space: what it keeps, and what HDBSCAN and k-means make of it. */
export function SpacesLab() {
  const [i, setI] = useState(ROWS.findIndex((r) => r.name === "PCA 5"));
  const r = ROWS[i]!;
  const dims = r.name.startsWith("PCA") ? Number(r.name.slice(4)) : 0;
  const ex = M07.reduce.explained;
  return (
    <Panel title="Reduce, then cluster: twelve spaces (recorded)">
      <Pick label="Space" value={String(i)} options={ROWS.map((x, j) => ({ value: String(j), label: x.name }))} onChange={(v) => setI(Number(v))} />
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="neighbours kept" value={f3(r.g.keep10)} sub="of the 10 nearest in 384-D" />
        <Stat label="same-intent neighbours" value={f3(r.g.agree10)} tone={r.g.agree10 >= 0.937 ? "good" : r.g.agree10 < 0.8 ? "bad" : "warn"} sub="384-D: 0.937" />
        <Stat label="10th neighbour / median" value={f3(r.g.core_ratio)} tone={r.g.core_ratio < 0.05 ? "good" : r.g.core_ratio > 0.4 ? "bad" : "warn"} sub="384-D: 0.607" />
        <Stat label="HDBSCAN ARI" value={f3(r.hdb.ari)} tone={r.hdb.ari > 0.85 ? "good" : r.hdb.ari < 0.5 ? "bad" : "warn"} sub={`${r.hdb.clusters} clusters, ${pct(r.hdb.noise)} noise`} />
        <Stat label="k-means ARI" value={f3(r.km.ari)} tone={r.km.ari > 0.85 ? "good" : r.km.ari < 0.6 ? "bad" : "warn"} sub="k = 18" />
        <Stat label="variance kept" value={r.variance === null ? "—" : pct(r.variance)} sub={r.variance === null ? "PCA only" : `first ${dims} components`} />
      </div>
      <div className="mt-3 flex h-14 items-end gap-px" aria-hidden>
        {ex.map((v, j) => (
          <div key={j} className={`flex-1 rounded-t ${j < dims ? "bg-emerald-300" : "bg-emerald-400/30"}`} style={{ height: `${(v / ex[0]!) * 100}%` }} />
        ))}
      </div>
      <Status>
        {r.name}: keeps {pct(r.g.keep10)} of each query&apos;s 10 nearest neighbours, {pct(r.g.agree10)} of its neighbours share its intent, and the 10th neighbour sits at {f3(r.g.core_ratio)} of the median distance. HDBSCAN finds {r.hdb.clusters} clusters with {pct(r.hdb.noise)} noise (ARI {f3(r.hdb.ari)}); k-means reaches ARI {f3(r.km.ari)}.
      </Status>
      <Note>Bars: the share of variance in each of the first 50 principal components; green ones are kept by the PCA you picked.</Note>
    </Panel>
  );
}

/** Lab: one query's 10 nearest neighbours in 384-D and in UMAP 5-D, distances relative to each space's median. */
export function NeighbourhoodLab() {
  const [q, setQ] = useState(0);
  const raw = useMemo(() => nearest("raw", q), [q]);
  const um = useMemo(() => nearest("umap5", q), [q]);
  const rawSet = new Set(raw.map((n) => n.j));
  const kept = um.filter((n) => rawSet.has(n.j)).length;
  const same = (ns: { j: number }[]) => ns.filter((n) => Y[n.j] === Y[q]).length;
  const mark = (j: number) => `${Y[j] === Y[q] ? "✓" : "✗"} ${IDS[Y[j]!]}`;
  return (
    <Panel title="One query's neighbourhood before and after UMAP (computed in your browser)">
      <Slider label="Query" value={q} min={0} max={M07.y.length - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} hint={`“${M07.texts[q]}” (${IDS[Y[q]!]})`} />
      <DataTable
        label="Nearest neighbours"
        head={["#", "384-D: distance / median", "intent (384-D)", "UMAP 5-D: distance / median", "intent (UMAP)"]}
        rows={raw.map((n, r) => [r + 1, f3(n.rel), mark(n.j), f3(um[r]!.rel), mark(um[r]!.j)])}
      />
      <Status>
        In 384-D the 10th neighbour is at {f3(raw[9]!.rel)} of the median distance; in UMAP 5-D at {f3(um[9]!.rel)}. UMAP keeps {kept} of the 10 neighbours; {same(raw)} of 10 share the intent in 384-D, {same(um)} of 10 in UMAP 5-D.
      </Status>
      <Note>Distances are divided by each space&apos;s own median distance between pairs, so the two columns can be compared.</Note>
    </Panel>
  );
}
