/** Lesson 7 (self-consistency): the 8-ticket extraction recordings, each prompt and ticket answered once at
 *  temperature 0 (sample 0, with token log-probabilities) and three times at 0.8 (samples 1–3). Same rules as the
 *  exercise and deep/worked/self-consistency.py. */
import type { ModelName } from "./lesson";
import { problems, readJson, TICKETS, X } from "./structured";

export const FIELDS = ["category", "amount", "currency", "urgent"] as const;
export type Value = string | number | boolean | null;
/** An answer's four fields, the currency upper-cased so equal answers compare equal; null if it can't be read. */
export type Read = [string, number | null, string | null, boolean] | null;

export function read(out: string): Read {
  const x = readJson(out).value;
  if (problems(x).length) return null;
  const o = x as { category: string; amount: number | null; currency: string | null; urgent: boolean };
  return [o.category, o.amount, o.currency ? o.currency.toUpperCase() : null, o.urgent];
}
export const TRUTH = TICKETS.map((t) => [t.gold.category, t.gold.amount, t.gold.currency, t.gold.urgent] as const);

/** Field j of each answer read: an answer that can't be read has no vote (a null amount is a value). */
export const votes = (answers: Read[], j: number): Value[] => answers.filter((a) => a !== null).map((a) => a![j] as Value);
/** The most common value; a tie goes to the value seen first; "no answer" if there are none. */
export function vote(values: Value[]): Value | "no answer" {
  const counts = new Map<Value, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  let best: Value | "no answer" = "no answer", n = 0;
  for (const [v, c] of counts) if (c > n) [best, n] = [v, c];
  return best;
}
/** How many samples give field j the temperature-0 answer's value; 0 if that answer can't be read. */
export const agreement = (greedy: Read, samples: Read[], j: number) => (greedy === null ? 0 : samples.filter((s) => s !== null && s[j] === greedy[j]).length);

/** Where the value after the last '"key":' starts and ends. */
export function valueSpan(out: string, key: string): [number, number] | null {
  const keys = Array.from(out.matchAll(new RegExp(`"${key}"\\s*:\\s*`, "g")));
  const last = keys.at(-1);
  if (!last) return null;
  const m = /"[^"]*"|-?[\d.]+|true|false|null/y;
  m.lastIndex = last.index! + last[0].length;
  const v = m.exec(out);
  return v ? [v.index, v.index + v[0].length] : null;
}
/** exp of the summed log-probabilities of every token overlapping the span. */
export function valueProb(lengths: number[], logprobs: number[], [start, end]: [number, number]): number {
  let lp = 0, pos = 0;
  lengths.forEach((n, i) => {
    if (pos < end && pos + n > start) lp += logprobs[i]!;
    pos += n;
  });
  return Math.exp(lp);
}

/** The chance a majority of k independent answers is right, each right with probability p (a tie counts half). */
export function majority(p: number, k: number): number {
  let total = 0, comb = 1;
  for (let r = 0; r <= k; r++) {
    if (r > 0) comb = (comb * (k - r + 1)) / r;
    const w = comb * p ** r * (1 - p) ** (k - r);
    total += 2 * r > k ? w : 2 * r === k ? w / 2 : 0;
  }
  return total;
}
export function samplesNeeded(p: number, target: number, most = 101): number | null {
  for (let k = 1; k <= most; k += 2) if (majority(p, k) >= target) return k;
  return null;
}
/** The chance a right answer scores higher than a wrong one; a tie counts half. */
export function auc(right: number[], wrong: number[]): number {
  let s = 0;
  for (const r of right) for (const w of wrong) s += r > w ? 1 : r === w ? 0.5 : 0;
  return s / (right.length * wrong.length);
}
/** Of the budget lowest-scoring answers (ties keep their order), how many are wrong. */
export function caught(scores: number[], ok: boolean[], budget: number): number {
  const order = scores.map((_, i) => i).sort((a, b) => scores[a]! - scores[b]! || a - b);
  return order.slice(0, budget).filter((i) => !ok[i]).length;
}

/** One prompt and ticket: its four answers (temperature 0, then 3 samples at 0.8) and, per field, what each signal says. */
export interface Case {
  combo: string;
  ticket: number;
  outs: string[];
  answers: Read[];
  fields: { greedy: Value | "unreadable"; samples: (Value | "unreadable")[]; vote: Value | "no answer"; truth: Value; agree: number; prob: number | null; greedyRight: boolean; voteRight: boolean }[];
}
const cache = new Map<ModelName, Case[]>();
export function cases(model: ModelName): Case[] {
  if (!cache.has(model)) {
    const runs = X.runs[model];
    cache.set(model, Object.keys(runs).sort().flatMap((combo) => TICKETS.map((_, t) => {
      const outs = runs[combo]!.out.slice(t * 4, t * 4 + 4);
      const answers = outs.map(read);
      const [lengths, logprobs] = X.lp[model][combo]![t]!;
      return {
        combo, ticket: t, outs, answers,
        fields: FIELDS.map((f, j) => {
          const g = answers[0]!, truth = TRUTH[t]![j]!, span = g ? valueSpan(outs[0]!, f) : null;
          const v = vote(votes(answers.slice(1), j));
          return {
            greedy: g ? (g[j] as Value) : "unreadable", samples: answers.slice(1).map((a) => (a ? (a[j] as Value) : "unreadable")), vote: v, truth,
            agree: agreement(g, answers.slice(1), j), prob: span ? valueProb(lengths, logprobs, span) : null,
            greedyRight: g !== null && g[j] === truth, voteRight: v === truth,
          };
        }),
      };
    })));
  }
  return cache.get(model)!;
}

/** Per field, over every prompt and ticket: right at temperature 0, one sample at 0.8 (mean of 3), the 3 samples' vote. */
export function voteStats(model: ModelName) {
  const cs = cases(model);
  return FIELDS.map((f, j) => ({
    field: f,
    greedy: cs.filter((c) => c.fields[j]!.greedyRight).length,
    single: cs.reduce((s, c) => s + c.answers.slice(1).filter((a) => a !== null && a[j] === TRUTH[c.ticket]![j]).length, 0) / 3,
    vote: cs.filter((c) => c.fields[j]!.voteRight).length,
    fixed: cs.filter((c) => c.fields[j]!.voteRight && !c.fields[j]!.greedyRight).length,
    broken: cs.filter((c) => !c.fields[j]!.voteRight && c.fields[j]!.greedyRight).length,
  }));
}

/** Every temperature-0 field as (agreement, probability or -1 if unreadable, right). */
export function signalRows(model: ModelName) {
  return cases(model).flatMap((c) => c.fields.map((f, j) => ({ combo: c.combo, ticket: c.ticket, field: FIELDS[j]!, agree: f.agree, prob: f.prob ?? -1, ok: f.greedyRight })));
}
export type Signal = "agree" | "prob";
/** Send the budget least confident fields by one signal to review: how many errors it catches. */
export function review(model: ModelName, signal: Signal, budget: number) {
  const rows = signalRows(model), ok = rows.map((r) => r.ok), scores = rows.map((r) => r[signal]);
  const wrong = ok.filter((x) => !x).length;
  return {
    fields: rows.length, wrong, caught: wrong ? caught(scores, ok, budget) : 0,
    auc: wrong ? auc(scores.filter((_, i) => ok[i]), scores.filter((_, i) => !ok[i])) : null,
  };
}
