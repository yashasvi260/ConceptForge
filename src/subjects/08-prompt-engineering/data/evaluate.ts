/** Lesson 9 (evaluate-prompts): the eleven prompts recorded on Module 06's 400 test queries, with intervals, paired tests
 *  and a split-half selection. Same rules and the same random splits as deep/worked/evaluate-prompts.py. */
import { answers as letterAnswers, LETTERS } from "./fewshot";
import { answers as labelAnswers, LABELS, TRUTH } from "./instructions";
import type { ModelName } from "./lesson";

export const PROMPTS = ["bare", "names", "descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3", "message-first", "guard", "letters", "fewshot"] as const;
export type Prompt = (typeof PROMPTS)[number];
/** Equivalent wordings: the descriptions prompt with its categories in five orders. */
export const ORDER_PROMPTS: Prompt[] = ["descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3"];
export const PROMPT_NOTES: Record<Prompt, string> = {
  bare: "lesson 2: no format line, message unlabelled",
  names: "category names",
  descriptions: "category names and descriptions",
  reversed: "descriptions, categories reversed",
  shuffle1: "descriptions, categories shuffled (1)",
  shuffle2: "descriptions, categories shuffled (2)",
  shuffle3: "descriptions, categories shuffled (3)",
  "message-first": "descriptions, message before the categories",
  guard: "descriptions, \"none\" allowed",
  letters: "Module 06: answer with a letter",
  fewshot: "letters with 20 examples",
};
export const N = TRUTH.length;
const Z = 1.959964;

const memo = new Map<string, number[]>();
/** 1 for each query answered right, else 0 (lesson 2's parser; Module 06's letters for letters and few-shot). */
export function correct(model: ModelName, prompt: Prompt): number[] {
  const key = `${model}|${prompt}`;
  if (!memo.has(key)) {
    const pred = prompt === "letters" || prompt === "fewshot"
      ? letterAnswers(model, prompt).map((i) => (i >= 0 && i < LETTERS.length ? LABELS[i]! : null))
      : labelAnswers(model, prompt);
    memo.set(key, pred.map((p, i) => (p === TRUTH[i] ? 1 : 0)));
  }
  return memo.get(key)!;
}
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

/** Round half up (as the worked script does), then format. */
const halfUp = (x: number, d: number) => Math.floor(x * 10 ** d + 0.5) / 10 ** d;
export const pct = (x: number) => `${halfUp(100 * x, 1).toFixed(1)}%`;
/** Percentage points with a sign. */
export function pts(x: number): string {
  const v = halfUp(100 * x, 1);
  return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);
}
export const pval = (p: number) => (p < 0.001 ? "< 0.001" : halfUp(p, 3).toFixed(3));

/** 95% Wilson interval of k right out of n. */
export function wilson(k: number, n: number): [number, number] {
  if (n === 0) return [0, 1];
  const p = k / n, d = 1 + (Z * Z) / n;
  const centre = (p + (Z * Z) / (2 * n)) / d;
  const half = (Z * Math.sqrt((p * (1 - p)) / n + (Z * Z) / (4 * n * n))) / d;
  return [centre - half, centre + half];
}
export const interval = ([lo, hi]: [number, number]) => `${pct(lo).slice(0, -1)}–${pct(hi)}`;

/** Every prompt's right answers on the given queries, best first (a tie keeps the prompts' order). */
export function ranks(model: ModelName, queries?: number[]) {
  const idx = queries ?? Array.from({ length: N }, (_, i) => i);
  return PROMPTS.map((p) => {
    const c = correct(model, p);
    const k = sum(idx.map((i) => c[i]!));
    return { prompt: p, k, n: idx.length, acc: k / idx.length, ci: wilson(k, idx.length) };
  }).sort((a, b) => b.k - a.k);
}

/** log C(n, k), for exact binomial sums over hundreds of queries without overflow. */
function logComb(n: number, k: number): number {
  let s = 0;
  for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
  return s;
}
/** McNemar's exact test: queries only A got right, only B got right, and the two-sided p-value. */
export function mcnemar(a: number[], b: number[]) {
  let onlyA = 0, onlyB = 0;
  a.forEach((x, i) => { if (x && !b[i]) onlyA++; else if (!x && b[i]) onlyB++; });
  const n = onlyA + onlyB, k = Math.min(onlyA, onlyB);
  let tail = 0;
  for (let i = 0; i <= k; i++) tail += Math.exp(logComb(n, i) - n * Math.LN2);
  return { onlyA, onlyB, p: n ? Math.min(1, 2 * tail) : 1 };
}

/** 95% interval of B − A from the per-query differences (paired). */
export function pairedInterval(a: number[], b: number[]): [number, number] {
  const d = b.map((x, i) => x - a[i]!);
  const m = sum(d) / d.length;
  const se = Math.sqrt(sum(d.map((x) => (x - m) ** 2)) / (d.length - 1) / d.length);
  return [m - Z * se, m + Z * se];
}
/** 95% interval of B − A treating the two runs as separate samples (unpaired). */
export function unpairedInterval(a: number[], b: number[]): [number, number] {
  const pa = sum(a) / a.length, pb = sum(b) / b.length;
  const se = Math.sqrt((pa * (1 - pa)) / a.length + (pb * (1 - pb)) / b.length);
  return [pb - pa - Z * se, pb - pa + Z * se];
}

/** MINSTD (Park and Miller): x ← 48271·x mod (2³¹ − 1). Exact in doubles, so Python and the page draw the same numbers. */
export function minstd(seed: number): () => number {
  let x = seed;
  return () => (x = (x * 48271) % 2147483647);
}
/** 0..n−1 shuffled by Fisher–Yates. */
export function shuffled(n: number, next: () => number): number[] {
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = next() % (i + 1);
    [idx[i], idx[j]] = [idx[j]!, idx[i]!];
  }
  return idx;
}

/** Percentile bootstrap of B − A: resample queries with replacement, together (paired) or each run on its own (unpaired). */
export function bootstrap(a: number[], b: number[], paired: boolean, reps = 2000, seed = 1): [number, number] {
  const next = minstd(seed), n = a.length, diffs: number[] = [];
  for (let r = 0; r < reps; r++) {
    let s = 0;
    for (let k = 0; k < n; k++) {
      const i = next() % n;
      s += b[paired ? i : next() % n]! - a[i]!;
    }
    diffs.push(s / n);
  }
  diffs.sort((x, y) => x - y);
  return [diffs[Math.floor(0.025 * reps)]!, diffs[Math.ceil(0.975 * reps) - 1]!];
}

export const SPLITS = 1000;
export interface Split { dev: number[]; other: number[]; devK: number[]; otherK: number[]; best: number }
/** The worked script's 1,000 splits into two halves (MINSTD seeded 1), and the prompt each half-split picks. */
export function splits(model: ModelName): Split[] {
  const C = PROMPTS.map((p) => correct(model, p)), next = minstd(1), out: Split[] = [];
  for (let s = 0; s < SPLITS; s++) {
    const idx = shuffled(N, next);
    const dev = idx.slice(0, N / 2), other = idx.slice(N / 2);
    const devK = C.map((c) => sum(dev.map((i) => c[i]!)));
    const otherK = C.map((c) => sum(other.map((i) => c[i]!)));
    let best = 0;
    devK.forEach((k, i) => { if (k > devK[best]!) best = i; });
    out.push({ dev, other, devK, otherK, best });
  }
  return out;
}
const splitMemo = new Map<ModelName, Split[]>();
export function winner(model: ModelName) {
  if (!splitMemo.has(model)) splitMemo.set(model, splits(model));
  const all = splitMemo.get(model)!;
  const counts = PROMPTS.map((_, i) => all.filter((s) => s.best === i).length);
  const top = counts.indexOf(Math.max(...counts));
  const dev = sum(all.map((s) => s.devK[s.best]!)) / (SPLITS * (N / 2));
  const other = sum(all.map((s) => s.otherK[s.best]!)) / (SPLITS * (N / 2));
  return { all, counts, top: PROMPTS[top]!, share: Math.floor((counts[top]! * 100) / SPLITS), kinds: counts.filter((c) => c > 0).length, dev, other };
}

/** How many p-values Holm's method rejects at alpha: the smallest against alpha/m, the next against alpha/(m − 1), … */
export function holm(ps: number[], alpha = 0.05): number {
  const s = [...ps].sort((x, y) => x - y);
  let rejected = 0;
  for (const [i, p] of s.entries()) {
    if (p > alpha / (s.length - i)) break;
    rejected++;
  }
  return rejected;
}
/** All 55 pairs of prompts for one model. */
export function allPairs(model: ModelName) {
  const out: { a: Prompt; b: Prompt; p: number }[] = [];
  PROMPTS.forEach((a, i) => PROMPTS.slice(i + 1).forEach((b) => out.push({ a, b, p: mcnemar(correct(model, a), correct(model, b)).p })));
  return out;
}

/** Queries for 80% power to detect a difference delta (McNemar, 5% two-sided) when the prompts disagree on a share d. */
export function queriesNeeded(delta: number, d: number, zBeta = 0.841621): number {
  return Math.ceil((Z * Math.sqrt(d) + zBeta * Math.sqrt(d - delta ** 2)) ** 2 / delta ** 2);
}
