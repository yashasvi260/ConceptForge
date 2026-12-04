/** Lesson 6's HDBSCAN pieces in TypeScript, the same arithmetic as the Python exercises (deep/py/hdbscan): core
 *  distances, mutual reachability, Prim's minimum spanning tree and a single flat cut; plus full HDBSCAN (../hdbscan)
 *  with the hdbscan library's convention for min_samples. All on the stored UMAP 5-D coordinates. */
import { hdbscan } from "../hdbscan";
import { M07, ari } from "./lesson";

export interface Edge { i: number; j: number; w: number }

/** Mutual reachability max(core_a, core_b, d(a, b)), core = distance to the k-th nearest OTHER point. */
export function mutualReachability(Z: number[][], k = 10): { M: Float64Array; core: number[] } {
  const n = Z.length;
  const D = new Float64Array(n * n);
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) {
      let s = 0;
      for (let t = 0; t < Z[a]!.length; t++) s += (Z[a]![t]! - Z[b]![t]!) ** 2;
      D[a * n + b] = D[b * n + a] = Math.sqrt(s);
    }
  const core = Array.from({ length: n }, (_, a) => Array.from(D.subarray(a * n, (a + 1) * n)).sort((x, y) => x - y)[k]!);
  const M = new Float64Array(n * n);
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) M[a * n + b] = a === b ? 0 : Math.max(D[a * n + b]!, core[a]!, core[b]!);
  return { M, core };
}

/** Prim's algorithm from point 0: n − 1 edges in the order they join the tree. */
export function primMst(M: Float64Array, n: number): Edge[] {
  const inTree = new Array<boolean>(n).fill(false);
  inTree[0] = true;
  const best = Array.from(M.subarray(0, n));
  const via = new Array<number>(n).fill(0);
  const edges: Edge[] = [];
  for (let s = 1; s < n; s++) {
    let j = -1;
    for (let t = 0; t < n; t++) if (!inTree[t] && (j < 0 || best[t]! < best[j]!)) j = t;
    edges.push({ i: via[j]!, j, w: best[j]! });
    inTree[j] = true;
    for (let t = 0; t < n; t++)
      if (!inTree[t] && M[j * n + t]! < best[t]!) {
        best[t] = M[j * n + t]!;
        via[t] = j;
      }
  }
  return edges;
}

/** Keep edges with weight ≤ eps; groups of at least minSize points are clusters 0, 1, …; the rest is noise (−1). */
export function cut(edges: Edge[], n: number, eps: number, minSize = 10): number[] {
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (a: number): number => {
    while (parent[a] !== a) a = parent[a] = parent[parent[a]!]!;
    return a;
  };
  for (const e of edges) if (e.w <= eps) parent[find(e.i)] = find(e.j);
  const roots = parent.map((_, i) => find(i));
  const size = new Map<number, number>();
  for (const r of roots) size.set(r, (size.get(r) ?? 0) + 1);
  const ids = new Map<number, number>();
  return roots.map((r) => {
    if (size.get(r)! < minSize) return -1;
    if (!ids.has(r)) ids.set(r, ids.size);
    return ids.get(r)!;
  });
}

let tree: { edges: Edge[]; core: number[] } | null = null;
/** The default space's tree (min_samples 10), computed once. */
export function defaultTree(): { edges: Edge[]; core: number[] } {
  if (tree) return tree;
  const { M, core } = mutualReachability(M07.umap5);
  tree = { edges: primMst(M, M07.umap5.length), core };
  return tree;
}

export interface Run { labels: number[]; glosh: number[]; clusters: number; noise: number; ari: number }
const summary = (labels: number[], glosh: number[] = []): Run => ({
  labels, glosh, clusters: new Set(labels.filter((l) => l >= 0)).size, noise: labels.filter((l) => l < 0).length / labels.length, ari: ari(labels),
});

/** One flat cut of the default tree. */
export const cutRun = (eps: number, minSize = 10): Run => summary(cut(defaultTree().edges, M07.umap5.length, eps, minSize));

const runs = new Map<number, Run>();
/** Full HDBSCAN (EOM) on the stored UMAP 5-D space. This implementation counts the point itself in min_samples,
 *  the hdbscan library doesn't, so the library's min_samples = mcs is minSamples = mcs + 1 here. */
export function hdbscanRun(minClusterSize: number): Run {
  const hit = runs.get(minClusterSize);
  if (hit) return hit;
  const { labels, outlierScores } = hdbscan(M07.umap5, { minClusterSize, minSamples: minClusterSize + 1 });
  const run = summary(labels, outlierScores);
  runs.set(minClusterSize, run);
  return run;
}
