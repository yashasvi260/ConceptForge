/** Lesson 5 (vector indexes) in the browser, the same as scripts/make-m09-lesson-data.py: exact search, and best-first
 *  search of the shipped HNSW graphs (Malkov & Yashunin 2018, Algorithm 2), with or without a filter. Cosines are
 *  summed in the same order as the Python, so both walk the same graph to the same results; labs.test.tsx pins the
 *  totals to the recorded ones. Cost is counted in comparisons: similarities computed. */
import { M09, QUERIES } from "./lesson";
import { vectors } from "./dense";

export interface Graph { levels: number[]; entry: number; links: number[][][] }
type Agg = [returned: number, ofExact: number, comparisons: number];
export type FilterName = "article" | "random10" | "random3";
export type FilterMode = "pre" | "post" | "keep" | "drop";
export const INDEX = (M09 as unknown as {
  index: {
    k: number; efConstruction: number; seed: number; Ms: number[]; efs: number[];
    graphs: Record<string, Graph>;
    /** per M: [ef, of the exact top 10 found (out of 5,000), comparisons (sum over 500 questions), gold paragraph in the top 10] */
    sweep: Record<string, [number, number, number, number][]>;
    exactGoldHits: number; greedyTop1: Record<string, number>;
    filterM: number; filterEfs: number[]; filterSets: Record<"random10" | "random3", number[]>;
    filters: Record<FilterName, Record<string, Record<FilterMode, Agg>>>;
    xy: [number, number][];
  };
}).index;
export const K = INDEX.k;
export const N_PARAS = INDEX.xy.length;
export const graph = (M: number) => INDEX.graphs[String(M)]!;

let qd: Float64Array[] | undefined;
/** Cosine of every question with every paragraph, summed in the Python's order; built once on first use. */
export function sims(qi: number): Float64Array {
  if (!qd) {
    const { docs, queries } = vectors();
    qd = queries.map((q) => Float64Array.from(docs, (d) => {
      let s = 0;
      for (let j = 0; j < q.length; j++) s += q[j]! * d[j]!;
      return s;
    }));
  }
  return qd[qi]!;
}

type Item = [sim: number, id: number];
/** Python's sort of (sim, id) tuples, reversed: best first, a tie broken by the higher id. */
const best = (a: Item, b: Item) => b[0] - a[0] || b[1] - a[1];

export interface Trace { layer: number; expanded: number[]; visited: number[] }

/** One layer, best first: expand the best unexpanded candidate until it is worse than the worst of the ef results.
 *  keep: only these may be results (the walk goes through the rest); walk: only these may be visited at all. */
export function searchLayer(sim: (i: number) => number, eps: number[], ef: number, links: number[][],
  keep?: (i: number) => boolean, walk?: (i: number) => boolean, trace?: Trace): { W: Item[]; n: number } {
  const visited = new Set(eps);
  let n = eps.length;
  const C: Item[] = eps.map((e) => [sim(e), e] as Item).sort(best);
  const W: Item[] = C.filter((c) => !keep || keep(c[1]));
  trace?.visited.push(...eps);
  while (C.length) {
    const [sc, c] = C.shift()!;
    if (W.length >= ef && sc < W[W.length - 1]![0]) break;
    trace?.expanded.push(c);
    for (const e of links[c]!) {
      if (visited.has(e) || (walk && !walk(e))) continue;
      visited.add(e);
      n++;
      trace?.visited.push(e);
      const se = sim(e);
      if (W.length < ef || se > W[W.length - 1]![0]) {
        C.push([se, e]);
        C.sort(best);
        if (!keep || keep(e)) {
          W.push([se, e]);
          W.sort(best);
          if (W.length > ef) W.pop();
        }
      }
    }
  }
  return { W, n };
}

/** Greedy (ef = 1) down the upper layers, then an ef-wide search of layer 0. Ids best first (up to ef), comparisons. */
export function hnswSearch(g: Graph, qi: number, ef: number, opts: { keep?: (i: number) => boolean; walk?: (i: number) => boolean; k?: number; traces?: Trace[] } = {}) {
  const s = sims(qi);
  const sim = (j: number) => s[j]!;
  let ep = [g.entry], n = 0;
  for (let lc = g.links.length - 1; lc > 0; lc--) {
    const t: Trace = { layer: lc, expanded: [], visited: [] };
    const r = searchLayer(sim, ep, 1, g.links[lc]!, undefined, undefined, t);
    opts.traces?.push(t);
    n += r.n;
    ep = [r.W[0]![1]];
  }
  const t: Trace = { layer: 0, expanded: [], visited: [] };
  const r = searchLayer(sim, ep, Math.max(ef, opts.k ?? K), g.links[0]!, opts.keep, opts.walk, t);
  opts.traces?.push(t);
  return { ids: r.W.map((w) => w[1]), n: n + r.n };
}

/** Exact search: score every allowed paragraph, best first, ties by the lower id. */
export function exactTop(qi: number, allowed?: Iterable<number>, k = K): number[] {
  const s = sims(qi);
  const ids = allowed ? [...allowed] : Array.from({ length: N_PARAS }, (_, i) => i);
  return ids.sort((a, b) => s[b]! - s[a]! || a - b).slice(0, k);
}

export const GOLD = QUERIES.map((q) => q.gold);
const titles = M09.docs.map((d) => d.title);
export const TITLES = titles;
/** The paragraphs a filter allows for question qi. */
export function allowedFor(f: FilterName, qi: number): Set<number> {
  if (f === "article") return new Set(titles.flatMap((t, j) => (t === titles[GOLD[qi]!] ? [j] : [])));
  return new Set(INDEX.filterSets[f]);
}

/** All 500 questions at one setting: of the exact top 10 found (out of 5,000), comparisons, gold in the top 10. */
export function sweepRow(M: number, ef: number): [number, number, number] {
  const g = graph(M);
  let hits = 0, comps = 0, gold = 0;
  for (let qi = 0; qi < GOLD.length; qi++) {
    const { ids, n } = hnswSearch(g, qi, ef);
    const top = ids.slice(0, K);
    const truth = new Set(exactTop(qi));
    hits += top.filter((i) => truth.has(i)).length;
    comps += n;
    gold += top.includes(GOLD[qi]!) ? 1 : 0;
  }
  return [hits, comps, gold];
}

/** One question under a filter, by each method: the results and the comparisons spent. */
export function filtered(f: FilterName, qi: number, ef: number, mode: FilterMode, M = INDEX.filterM): { ids: number[]; n: number } {
  const allowed = allowedFor(f, qi);
  const inside = (e: number) => allowed.has(e);
  if (mode === "pre") return { ids: exactTop(qi, allowed), n: allowed.size };
  const g = graph(M);
  if (mode === "post") {
    const r = hnswSearch(g, qi, ef);
    return { ids: r.ids.filter(inside).slice(0, K), n: r.n };
  }
  const r = hnswSearch(g, qi, ef, mode === "keep" ? { keep: inside } : { keep: inside, walk: inside });
  return { ids: r.ids.slice(0, K), n: r.n };
}

/** All 500 questions under a filter: [results returned, of the exact filtered top 10, comparisons], summed. */
export function filterAgg(f: FilterName, ef: number, mode: FilterMode): Agg {
  const agg: Agg = [0, 0, 0];
  for (let qi = 0; qi < GOLD.length; qi++) {
    const truth = new Set(exactTop(qi, allowedFor(f, qi)));
    const { ids, n } = filtered(f, qi, ef, mode);
    agg[0] += ids.length;
    agg[1] += ids.filter((i) => truth.has(i)).length;
    agg[2] += n;
  }
  return agg;
}
