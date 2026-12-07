/** Lesson 2 (instructions): parsing and scoring the recorded runs. Same rules as the exercise and the worked script. */
import { M08, type ModelName, type OrderName, type Variant } from "./lesson";

const I = M08.instructions;
export const LABELS = M08.m06.labels;
export const TRUTH = M08.m06.test.y.map((i) => LABELS[i]!);
const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** The category an answer names first, as a whole word, ignoring case and spaces for underscores; null if none. */
export function parseLabel(answer: string, labels: readonly string[], allowNone = false): string | null {
  const text = answer.toLowerCase();
  let best: [number, string] | null = null;
  for (const label of allowNone ? [...labels, "none"] : labels) {
    const m = new RegExp(`(?<![a-z_])${esc(label).replace(/_/g, "[_ ]")}(?![a-z_])`).exec(text);
    if (m && (best === null || m.index < best[0])) best = [m.index, label];
  }
  return best ? best[1] : null;
}

/** The answer as a category only if it is exactly one (after trimming and lowercasing). */
export const exactLabel = (answer: string, allowNone = false): string | null => {
  const a = answer.trim().toLowerCase();
  return LABELS.includes(a) || (allowNone && a === "none") ? a : null;
};

export type Split = "test" | "oos";
export const run = (model: ModelName, v: Variant, split: Split = "test") => I.runs[model][`${v}/${split}`]!;
const memo = new Map<string, (string | null)[]>();
/** Parsed answers of one run. */
export function answers(model: ModelName, v: Variant, split: Split = "test", lenient = true): (string | null)[] {
  const allowNone = v === "guard";
  const key = `${model}|${v}|${split}|${lenient}`;
  if (!memo.has(key)) memo.set(key, run(model, v, split).out.map((o) => (lenient ? parseLabel(o, LABELS, allowNone) : exactLabel(o, allowNone))));
  return memo.get(key)!;
}
export const right = (pred: (string | null)[]) => pred.filter((p, i) => p === TRUTH[i]).length;
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

export function ladder(model: ModelName, v: Variant) {
  const r = run(model, v);
  return {
    promptTokens: mean(r.pt), outputTokens: mean(r.et),
    onlyCategory: r.out.filter((o) => LABELS.includes(o.trim().toLowerCase())).length,
    exact: right(answers(model, v, "test", false)), parsed: right(answers(model, v)),
  };
}

/** Two runs query by query. */
export function compare(a: (string | null)[], b: (string | null)[]) {
  return {
    changed: a.filter((p, i) => p !== b[i]).length,
    gained: a.filter((p, i) => p !== TRUTH[i] && b[i] === TRUTH[i]).length,
    lost: a.filter((p, i) => p === TRUTH[i] && b[i] !== TRUTH[i]).length,
  };
}

export const ORDER_VARIANT: Record<OrderName, Variant> = { original: "descriptions", reversed: "reversed", shuffle1: "shuffle1", shuffle2: "shuffle2", shuffle3: "shuffle3" };
export function stability(model: ModelName) {
  const runs = Object.values(ORDER_VARIANT).map((v) => answers(model, v));
  const acc = runs.map((r) => right(r) / TRUTH.length);
  const q = TRUTH.map((_, i) => runs.map((r) => r[i]));
  return {
    lowest: Math.min(...acc), highest: Math.max(...acc),
    agree: q.filter((ps) => new Set(ps).size === 1).length,
    allRight: q.filter((ps, i) => ps.every((p) => p === TRUTH[i])).length,
    anyRight: q.filter((ps, i) => ps.some((p) => p === TRUTH[i])).length,
  };
}

/** How often each category was answered in one run (index = position in LABELS). */
export const labelCounts = (pred: (string | null)[]) => LABELS.map((l) => pred.filter((p) => p === l).length);

export function guardRow(model: ModelName, v: "descriptions" | "guard") {
  const p = answers(model, v === "guard" ? "guard" : "descriptions");
  const o = answers(model, v, "oos");
  return {
    accuracy: right(p) / TRUTH.length, inNone: p.filter((x) => x === "none").length,
    changed: compare(answers(model, "descriptions"), p).changed,
    oosNone: o.filter((x) => x === "none").length, oosLabelled: o.filter((x) => x !== null && x !== "none").length, oos: o.length,
  };
}

/** Out-of-scope intents with how many of their queries were answered none. */
export function byIntent(model: ModelName, v: "descriptions" | "guard") {
  const o = answers(model, v, "oos");
  const rows = new Map<string, { intent: string; none: number; total: number; answers: string[] }>();
  I.oos.intents.forEach((intent, i) => {
    const r = rows.get(intent) ?? { intent, none: 0, total: 0, answers: [] };
    r.total++;
    if (o[i] === "none") r.none++;
    else r.answers.push(o[i] ?? "(unparsed)");
    rows.set(intent, r);
  });
  return [...rows.values()];
}

/** The exact text sent for one query (before the chat template). */
export const promptText = (v: Variant, i: number, split: Split = "test") =>
  I.prompts[v].replace("{message}", (split === "test" ? M08.m06.test.texts : I.oos.texts)[i]!);
