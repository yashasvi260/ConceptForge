/** Lesson 4's geometry in TypeScript, the same measures as the Python exercises (deep/py/reduce): relative contrast,
 *  HDBSCAN's core distance (10th other point) over the median pairwise distance, and a query's 10 nearest neighbours. */
import { mulberry32 } from "../random";
import { minilmVectors } from "./embed";
import { M07 } from "./lesson";

type Vec = ArrayLike<number>;

/** All pairwise Euclidean distances, row-major n × n. */
export function pairwise(X: Vec[]): Float64Array {
  const n = X.length;
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      const a = X[i]!, b = X[j]!;
      for (let t = 0; t < a.length; t++) {
        const d = a[t]! - b[t]!;
        s += d * d;
      }
      D[i * n + j] = D[j * n + i] = Math.sqrt(s);
    }
  }
  return D;
}

export interface Spread { contrast: number; coreRatio: number; median: number; core: number; hist: number[] }

/** Contrast over the first 200 points, core/median ratio, and a histogram of distance / median in [0, 2). */
export function spread(D: Float64Array, n: number, bins = 40): Spread {
  const pairs: number[] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push(D[i * n + j]!);
  pairs.sort((a, b) => a - b);
  const m = pairs.length;
  const median = m % 2 ? pairs[(m - 1) / 2]! : (pairs[m / 2 - 1]! + pairs[m / 2]!) / 2;
  let contrast = 0, core = 0;
  for (let i = 0; i < n; i++) {
    const row = Array.from(D.subarray(i * n, (i + 1) * n)).filter((_, j) => j !== i).sort((a, b) => a - b);
    core += row[9]!;
    if (i < 200) contrast += (row[row.length - 1]! - row[0]!) / row[0]!;
  }
  const hist = new Array<number>(bins).fill(0);
  for (const p of pairs) hist[Math.min(bins - 1, Math.floor((p / median / 2) * bins))]! += 1;
  return { contrast: contrast / Math.min(200, n), coreRatio: core / n / median, median, core: core / n, hist };
}

const cache = new Map<string, Spread>();
/** "queries" = the 540 MiniLM vectors; otherwise 540 uniform random points in d dimensions (seeded, so stable). */
export function spreadFor(data: "queries" | number): Spread {
  const key = String(data);
  const hit = cache.get(key);
  if (hit) return hit;
  let X: Vec[];
  if (data === "queries") X = minilmVectors().slice(0, M07.y.length);
  else {
    const rnd = mulberry32(1);
    X = Array.from({ length: 540 }, () => Float64Array.from({ length: data }, () => rnd()));
  }
  const s = spread(pairwise(X), X.length);
  cache.set(key, s);
  return s;
}

const spaces = new Map<string, { D: Float64Array; median: number }>();
/** Distances in the 384-D space or the recorded UMAP 5-D space, with that space's median pairwise distance. */
export function space(name: "raw" | "umap5"): { D: Float64Array; median: number } {
  const hit = spaces.get(name);
  if (hit) return hit;
  const X = name === "raw" ? minilmVectors().slice(0, M07.y.length) : M07.umap5;
  const D = pairwise(X);
  const s = { D, median: spread(D, X.length, 1).median };
  spaces.set(name, s);
  return s;
}

/** Query i's k nearest other points in a space, with distance / that space's median. */
export function nearest(name: "raw" | "umap5", i: number, k = 10): { j: number; rel: number }[] {
  const { D, median } = space(name);
  const n = M07.y.length;
  return Array.from({ length: n }, (_, j) => j)
    .filter((j) => j !== i)
    .sort((a, b) => D[i * n + a]! - D[i * n + b]! || a - b)
    .slice(0, k)
    .map((j) => ({ j, rel: D[i * n + j]! / median }));
}
