/** Lesson 4 (few-shot): Module 06's letters and few-shot runs compared query by query, and the examples each way of
 *  choosing them would give every test query (MiniLM similarity). Same rules as deep/worked/few-shot.py. */
import { M08, type ModelName } from "./lesson";

const M = M08.m06;
export const LETTERS = "ABCDEFGHIJ";
export const Y = M.test.y;
export const YTR = M.train.y;

/** Module 06's parsing: a letter (trailing dots and spaces ignored), −1 if not a letter. */
export function letter(out: string): number {
  const s = out.replace(/[.\s]+$/, "");
  return s ? LETTERS.indexOf(s) : -1;
}
export type Kind = "letters" | "fewshot";
const memo = new Map<string, number[]>();
export function answers(model: ModelName, kind: Kind): number[] {
  const key = `${model}|${kind}`;
  if (!memo.has(key)) memo.set(key, M.runs[model][kind].out.map(letter));
  return memo.get(key)!;
}

export function effect(model: ModelName) {
  const a = answers(model, "letters"), b = answers(model, "fewshot");
  return {
    letters: a.filter((x, i) => x === Y[i]).length,
    fewshot: b.filter((x, i) => x === Y[i]).length,
    changed: a.filter((x, i) => x !== b[i]).length,
    gained: a.filter((x, i) => x !== Y[i] && b[i] === Y[i]).length,
    lost: a.filter((x, i) => x === Y[i] && b[i] !== Y[i]).length,
    exampleTokens: M08.anatomy[model].fewshot.fixed.examples!,
  };
}
export const letterCounts = (model: ModelName, kind: Kind) => LETTERS.split("").map((_, i) => answers(model, kind).filter((x) => x === i).length);

// MiniLM vectors: training queries 0–399, test queries 400–799, each normalised once.
let unit: Float64Array[] | null = null;
function vectors(): Float64Array[] {
  if (unit) return unit;
  const s = atob(M.vectors.int8_b64), d = M.vectors.dim;
  unit = Array.from({ length: s.length / d }, (_, i) => {
    const v = Float64Array.from({ length: d }, (_, j) => ((s.charCodeAt(i * d + j) << 24) >> 24) * M.vectors.scale);
    const n = Math.hypot(...v);
    return v.map((x) => x / n);
  });
  return unit;
}
const dot = (a: Float64Array, b: Float64Array) => a.reduce((s, x, i) => s + x * b[i]!, 0);
let sims: number[][] | null = null;
/** Cosine similarity of every test query (rows) to every training query (columns). */
export function similarities(): number[][] {
  if (sims) return sims;
  const v = vectors();
  sims = Array.from({ length: 400 }, (_, i) => Array.from({ length: 400 }, (_, j) => dot(v[400 + i]!, v[j]!)));
  return sims;
}
/** Training indices for one test query, most similar first (ties: lower index first). */
const rankCache = new Map<number, number[]>();
export function ranked(q: number): number[] {
  if (!rankCache.has(q)) {
    const s = similarities()[q]!;
    rankCache.set(q, s.map((_, j) => j).sort((a, b) => s[b]! - s[a]! || a - b));
  }
  return rankCache.get(q)!;
}

/** Module 06's 20 examples, as training indices. */
export const FIXED = [...M.prompts.fewshot.matchAll(/Message: (.*)\nLetter: [A-J]/g)].map((m) => M.train.texts.indexOf(m[1]!));

export type Strategy = "fixed" | "nearest" | "balanced";
/** The examples a strategy gives one test query, most similar first. */
export function choose(q: number, strategy: Strategy, k = 4): number[] {
  const r = ranked(q);
  if (strategy === "fixed") return r.filter((j) => FIXED.includes(j));
  if (strategy === "nearest") return r.slice(0, k);
  const seen = new Set<number>();
  return r.filter((j) => !seen.has(YTR[j]!) && !!seen.add(YTR[j]!));
}

export function vote(labels: number[]): number {
  const c = new Map<number, number>();
  for (const l of labels) c.set(l, (c.get(l) ?? 0) + 1);
  const best = Math.max(...c.values());
  return labels.find((l) => c.get(l) === best)!;
}
/** What the chosen examples hold, over all 400 test queries. Rounded half up in integer arithmetic. */
export function selectionStats(strategy: Strategy, k = 4) {
  const rows = Y.map((_, q) => choose(q, strategy, k).map((j) => YTR[j]!));
  const n = rows[0]!.length;
  const same = rows.reduce((s, ls, q) => s + ls.filter((l) => l === Y[q]).length, 0);
  const distinct = rows.reduce((s, ls) => s + new Set(ls).size, 0);
  return {
    k: n,
    covered: rows.filter((ls, q) => ls.includes(Y[q]!)).length,
    same: `${(Math.floor((same * 1000 + n * 200) / (n * 400)) / 10).toFixed(1)}%`,
    distinct: Math.floor((distinct * 100 + 200) / 400) / 100,
    voteRight: rows.filter((ls, q) => vote(ls) === Y[q]).length,
  };
}
/** Chance that k random examples (without replacement) include a given category: 1 − C(360, k) / C(400, k). */
export function randomCovered(k: number): number {
  let miss = 1;
  for (let i = 0; i < k; i++) miss *= (360 - i) / (400 - i);
  return 1 - miss;
}
