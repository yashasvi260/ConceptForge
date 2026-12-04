/** Lesson 5's UMAP pieces in TypeScript, the same arithmetic as the Python exercises (deep/py/umap): cosine kNN,
 *  rho and sigma by binary search, directed weights and their fuzzy union; plus a live 2-D UMAP (umap-js) followed
 *  by HDBSCAN, for the lab that lets you change the parameters. */
import { hdbscan } from "../hdbscan";
import { project2d } from "../umap";
import { minilmVectors } from "./embed";
import { M07, ari } from "./lesson";

export interface Knn { idx: number[][]; d: number[][]; rho: number[]; sigma: number[] }

/** rho = nearest non-zero distance; sigma so that Σ exp(−max(0, d − rho)/sigma) over the other neighbours = log2(k). */
export function smoothKnn(d: number[], nIter = 64, tol = 1e-5): { rho: number; sigma: number } {
  const target = Math.log2(d.length);
  const others = d.slice(1);
  const rho = Math.min(...others.filter((x) => x > 0));
  let lo = 0, hi = Infinity, s = 1;
  for (let it = 0; it < nIter; it++) {
    const total = others.reduce((a, x) => a + Math.exp(-Math.max(0, x - rho) / s), 0);
    if (Math.abs(total - target) < tol) break;
    if (total > target) {
      hi = s;
      s = (lo + hi) / 2;
    } else {
      lo = s;
      s = hi === Infinity ? s * 2 : (lo + hi) / 2;
    }
  }
  return { rho, sigma: s };
}

const knnCache = new Map<number, Knn>();
/** Every query's k nearest queries by cosine distance (itself first), with rho and sigma. */
export function knnGraph(k: number): Knn {
  const hit = knnCache.get(k);
  if (hit) return hit;
  const X = minilmVectors().slice(0, M07.y.length);
  const out: Knn = { idx: [], d: [], rho: [], sigma: [] };
  for (const a of X) {
    const dist = X.map((b) => {
      let s = 0;
      for (let t = 0; t < a.length; t++) s += a[t]! * b[t]!;
      return 1 - s;
    });
    const order = dist.map((_, j) => j).sort((p, q) => dist[p]! - dist[q]! || p - q).slice(0, k);
    const d = order.map((j) => dist[j]!);
    const { rho, sigma } = smoothKnn(d);
    out.idx.push(order);
    out.d.push(d);
    out.rho.push(rho);
    out.sigma.push(sigma);
  }
  knnCache.set(k, out);
  return out;
}

/** Directed weight i → j (0 if j isn't among i's neighbours). */
export function weight(g: Knn, i: number, j: number): number {
  const r = g.idx[i]!.indexOf(j);
  if (r <= 0) return 0;
  return Math.exp(-Math.max(0, g.d[i]![r]! - g.rho[i]!) / g.sigma[i]!);
}

export interface Edge { j: number; d: number; out: number; back: number; union: number }
/** Query i's neighbours with both directed weights and their fuzzy union a + b − ab. */
export function edges(i: number, k: number): Edge[] {
  const g = knnGraph(k);
  return g.idx[i]!.slice(1).map((j, r) => {
    const out = weight(g, i, j), back = weight(g, j, i);
    return { j, d: g.d[i]![r + 1]!, out, back, union: out + back - out * back };
  });
}

export interface LiveRun { xy: [number, number][]; labels: number[]; clusters: number; noise: number; ari: number }
const runs = new Map<string, LiveRun>();
/** umap-js to 2-D (Euclidean on unit vectors, same neighbour order as cosine), then HDBSCAN with min_cluster_size 10
 *  and the hdbscan library's core distance (10th other point; this implementation counts the point itself). */
export function liveUmap(nNeighbors: number, minDist: number, seed: number): LiveRun {
  const key = `${nNeighbors}:${minDist}:${seed}`;
  const hit = runs.get(key);
  if (hit) return hit;
  const X = minilmVectors().slice(0, M07.y.length).map((v) => Array.from(v));
  const xy = project2d(X, { nNeighbors, minDist, seed });
  const { labels } = hdbscan(xy, { minClusterSize: 10, minSamples: 11 });
  const run = { xy, labels, clusters: new Set(labels.filter((l) => l >= 0)).size, noise: labels.filter((l) => l < 0).length / labels.length, ari: ari(labels) };
  runs.set(key, run);
  return run;
}
