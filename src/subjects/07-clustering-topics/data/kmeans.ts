/** Lesson 3's k-means in TypeScript, the same algorithm as the Python exercises (deep/py/kmeans): Lloyd's iterations
 *  from a random, k-means++ or greedy k-means++ start, on the stored MiniLM vectors. The seeded generator differs
 *  from numpy's, so individual runs differ from the Python ones; the behaviour doesn't. */
import { mulberry32 } from "../random";
import { minilmVectors } from "./embed";
import { ari } from "./lesson";

export type Start = "random" | "kmeans++" | "greedy";
type Vec = Float64Array;

function sq(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i]! - b[i]!;
    s += d * d;
  }
  return s;
}

/** Index drawn with probability proportional to w. */
function draw(w: Float64Array, rnd: () => number): number {
  const total = w.reduce((a, b) => a + b, 0);
  let u = rnd() * total;
  for (let i = 0; i < w.length; i++) if ((u -= w[i]!) <= 0 && w[i]! > 0) return i;
  return w.length - 1;
}

export function startCentres(X: Vec[], k: number, start: Start, seed: number): Vec[] {
  const rnd = mulberry32(seed + 1);
  if (start === "random") {
    const idx = X.map((_, i) => i);
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(rnd() * (idx.length - i));
      [idx[i], idx[j]] = [idx[j]!, idx[i]!];
    }
    return idx.slice(0, k).map((i) => X[i]!.slice());
  }
  const trials = start === "greedy" ? 2 + Math.floor(Math.log(k)) : 1;
  const C = [X[Math.floor(rnd() * X.length)]!.slice()];
  let d: Float64Array = Float64Array.from(X, (x) => sq(x, C[0]!));
  while (C.length < k) {
    let best: { j: number; d: Float64Array; sum: number } | undefined;
    for (let t = 0; t < trials; t++) {
      const j = draw(d, rnd);
      const nd = Float64Array.from(X, (x, i) => Math.min(d[i]!, sq(x, X[j]!)));
      const sum = nd.reduce((a, b) => a + b, 0);
      if (!best || sum < best.sum) best = { j, d: nd, sum };
    }
    C.push(X[best!.j]!.slice());
    d = best!.d;
  }
  return C;
}

export interface Step { iteration: number; inertia: number; moved: number; ari: number }

function nearest(X: Vec[], C: Vec[]): { labels: number[]; inertia: number } {
  let inertia = 0;
  const labels = X.map((x) => {
    let bi = 0;
    let bd = Infinity;
    C.forEach((c, j) => {
      const d = sq(x, c);
      if (d < bd) [bd, bi] = [d, j];
    });
    inertia += bd;
    return bi;
  });
  return { labels, inertia };
}

/** Lloyd's algorithm: iteration 0 is the start; each later row is one update-then-reassign step. */
export function lloydTrace(X: Vec[], C0: Vec[], maxIter = 100): Step[] {
  let C = C0;
  let { labels, inertia } = nearest(X, C);
  const steps: Step[] = [{ iteration: 0, inertia, moved: X.length, ari: ari(labels) }];
  for (let it = 1; it <= maxIter; it++) {
    C = C.map((c, j) => {
      const members = X.filter((_, i) => labels[i] === j);
      if (!members.length) return c;
      const m = new Float64Array(c.length);
      for (const x of members) for (let i = 0; i < m.length; i++) m[i]! += x[i]! / members.length;
      return m;
    });
    const next = nearest(X, C);
    const moved = next.labels.filter((l, i) => l !== labels[i]).length;
    labels = next.labels;
    inertia = next.inertia;
    steps.push({ iteration: it, inertia, moved, ari: ari(labels) });
    if (moved === 0) break;
  }
  return steps;
}

const cache = new Map<string, Step[]>();
/** One whole k = 18 run on the 540 queries, cached by start and seed. */
export function runKmeans(start: Start, seed: number, k = 18): Step[] {
  const key = `${start}:${seed}:${k}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const X = minilmVectors();
  const steps = lloydTrace(X, startCentres(X, k, start, seed));
  cache.set(key, steps);
  return steps;
}
