/** Lesson 6 (hybrid search) in the browser, the same as scripts/make-m09-lesson-data.py: BM25 and dense scores fused
 *  by a weighted sum (raw, min-max or z-scored) or by reciprocal rank fusion (Cormack et al. 2009). Means and spreads
 *  are summed in plain loops, as in the Python, so fused scores are the same doubles and the gold ranks equal the
 *  recorded ones (labs.test.tsx pins them). Ties are broken by the shared shuffle, as for every ranker. */
import { bm25Scores, rankOf, rankOrder } from "./bm25";
import { M09, QUERIES } from "./lesson";
import { sims } from "./vectorIndex";

export type Norm = "raw" | "minmax" | "z";
export type Method = Norm | "rrf";
/** [questions right at rank 1, in the top 10, sum of reciprocal ranks]: over all 500, half A (first 250) and half B. */
export type Sums = [hit1: number, hit10: number, rr: number];
export interface Halves { all: Sums; A: Sums; B: Sums }
export const HYBRID = (M09 as unknown as {
  hybrid: {
    alphas: number[]; ks: number[]; depths: number[]; ws: number[];
    sweep: Record<Norm, Halves[]>; rrfK: Halves[]; depth: Record<"minmax" | "z" | "rrf", Halves[]>; wrrf: Halves[];
    ranks: Record<"bm25" | "dense" | Method, number[]>;
    bm25Top: number[]; denseTop: number[];
  };
}).hybrid;

const loopSum = (xs: ArrayLike<number>) => {
  let t = 0;
  for (let i = 0; i < xs.length; i++) t += xs[i]!;
  return t;
};
export function minmax(s: ArrayLike<number>): number[] {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < s.length; i++) { lo = Math.min(lo, s[i]!); hi = Math.max(hi, s[i]!); }
  return Array.from(s, (x) => (hi > lo ? (x - lo) / (hi - lo) : 0));
}
export function zscore(s: ArrayLike<number>): number[] {
  const m = loopSum(s) / s.length;
  const sd = Math.sqrt(loopSum(Array.from(s, (x) => (x - m) * (x - m))) / s.length);
  return Array.from(s, (x) => (sd > 0 ? (x - m) / sd : 0));
}
export const NORM: Record<Norm, (s: ArrayLike<number>) => number[]> = { raw: (s) => Array.from(s), minmax, z: zscore };

const cache = new Map<number, { bm25: number[]; dense: number[]; br: number[]; dr: number[] }>();
/** One question's two score lists and the rank each gives every paragraph. */
export function scoresOf(qi: number) {
  let c = cache.get(qi);
  if (!c) {
    const bm25 = bm25Scores(QUERIES[qi]!.q), dense = Array.from(sims(qi));
    const ranks = (s: number[]) => {
      const r = new Array<number>(s.length);
      rankOrder(s).forEach((d, i) => (r[d] = i + 1));
      return r;
    };
    c = { bm25, dense, br: ranks(bm25), dr: ranks(dense) };
    cache.set(qi, c);
  }
  return c;
}

/** alpha × dense + (1 − alpha) × BM25, each normalised over all 343 paragraphs. */
export function weighted(qi: number, norm: Norm, alpha: number): number[] {
  const { bm25, dense } = scoresOf(qi);
  const d = NORM[norm](dense), b = NORM[norm](bm25);
  return d.map((x, i) => alpha * x + (1 - alpha) * b[i]!);
}
/** Reciprocal rank fusion: 1/(k + BM25 rank) + 1/(k + dense rank). */
export function rrf(qi: number, k = 60): number[] {
  const { br, dr } = scoresOf(qi);
  return br.map((rb, i) => 1 / (k + rb) + 1 / (k + dr[i]!));
}
export function fusedScores(qi: number, method: Method, alpha = 0.5, k = 60): number[] {
  return method === "rrf" ? rrf(qi, k) : weighted(qi, method, alpha);
}
/** Gold paragraph's rank for every question under one fusion. */
export const goldRanks = (method: Method, alpha = 0.5, k = 60) => QUERIES.map((q, qi) => rankOf(fusedScores(qi, method, alpha, k), q.gold));

export const summarise = (ranks: number[]): Sums => [ranks.filter((r) => r === 1).length, ranks.filter((r) => r <= 10).length, loopSum(ranks.map((r) => 1 / r))];

/** Exact two-sided McNemar (binomial) p-value from the two discordant counts. */
export function mcnemarExact(a: number, c: number): number {
  const n = a + c, k = Math.min(a, c);
  if (n === 0) return 1;
  let tail = 0, term = Math.pow(0.5, n); // C(n, 0) / 2^n
  for (let i = 0; i <= k; i++) {
    tail += term;
    term *= (n - i) / (i + 1);
  }
  return Math.min(1, 2 * tail);
}
/** Questions one ranking gets right within the top `at` and the other doesn't, both ways. */
export function discordant(x: number[], y: number[], at: number): { xOnly: number[]; yOnly: number[] } {
  const xOnly: number[] = [], yOnly: number[] = [];
  x.forEach((r, i) => {
    if (r <= at && y[i]! > at) xOnly.push(i);
    else if (y[i]! <= at && r > at) yOnly.push(i);
  });
  return { xOnly, yOnly };
}
