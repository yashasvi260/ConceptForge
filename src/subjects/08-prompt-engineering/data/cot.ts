/** Lesson 6 (cot): GSM8K prompts, reading an answer out of reasoning text, checking its arithmetic, and the extraction
 *  recordings compared direct vs reasoning first. Same rules as the exercise and deep/worked/cot.py. */
import { M08, type ModelName, type Problem } from "./lesson";
import { fieldsRight as scoreFields, readJson, TICKETS, X } from "./structured";

export const GSM = M08.gsm8k.test;
export const EXAMPLES = M08.gsm8k.examples;

// The prompts (exercise part 1): Kojima et al.'s zero-shot and two-stage zero-shot CoT, Wei et al.'s few-shot CoT
export const zeroShot = (q: string) => `Q: ${q}\nA: The answer (arabic numerals) is`;
export const zeroShotCot = (q: string) => `Q: ${q}\nA: Let's think step by step.`;
export const answerPrompt = (q: string, reasoning: string) => `${zeroShotCot(q)} ${reasoning.trim()}\nTherefore, the answer (arabic numerals) is`;
export function fewShot(q: string, examples: Problem[] = EXAMPLES, cot = true): string {
  const blocks = examples.map((e) => `Q: ${e.question}\nA: ${cot ? e.solution + "\n" : ""}The answer is ${e.answer}.`);
  return [...blocks, `Q: ${q}\nA:`].join("\n\n");
}
export const PROMPTS = [
  { id: "zero", label: "zero-shot", build: (q: string) => zeroShot(q) },
  { id: "zero-cot", label: "zero-shot CoT", build: (q: string) => zeroShotCot(q) },
  { id: "few", label: "8 examples, answers only", build: (q: string) => fewShot(q, EXAMPLES, false) },
  { id: "few-cot", label: "8 worked examples (few-shot CoT)", build: (q: string) => fewShot(q) },
] as const;

// Reading the answer (part 2)
const NUM = String.raw`\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?`;
/** "$1,200" → 1200, "80%" → 80 (or 0.8 with pct). */
export function value(s: string, pct = false): number {
  const t = s.replace(/[$,]/g, "");
  return t.endsWith("%") ? Number(t.slice(0, -1)) / (pct ? 100 : 1) : Number(t);
}
export const numbers = (text: string) => Array.from(text.matchAll(new RegExp(`-?${NUM}`, "g")), (m) => value(m[0]));
export const firstNumber = (text: string) => numbers(text)[0] ?? null;
export const lastNumber = (text: string) => numbers(text).at(-1) ?? null;
export function readAnswer(text: string): number | null {
  const m = new RegExp(`answer is\\s*(-?${NUM})`, "i").exec(text);
  return m ? value(m[1]!) : lastNumber(text);
}

// Checking the steps (part 3): numbers joined by + − × ÷, "=", a number; % read as /100 or as a plain number
const OP = String.raw`\s*[-+*/x×]\s*`;
const EQ = new RegExp(String.raw`(?<![\w.,$%*/+×=-])(?<![\d*/+x×-] )(${NUM}(?:${OP}${NUM})+)\s*=\s*(-?${NUM})(?![\d,]|\.\d|${OP}[\d.$])`, "g");
/** Left to right, × and ÷ before + and −: all the pattern lets through (no brackets, no unary minus). */
function calc(expr: string, pct: boolean): number {
  const toks = Array.from(expr.matchAll(new RegExp(`${NUM}|[-+*/x×]`, "g")), (m) => m[0]);
  let sum = 0, sign = 1, term = value(toks[0]!, pct);
  for (let i = 1; i < toks.length; i += 2) {
    const op = toks[i]!, n = value(toks[i + 1]!, pct);
    if (op === "+" || op === "-") {
      sum += sign * term;
      sign = op === "+" ? 1 : -1;
      term = n;
    } else term = op === "/" ? term / n : term * n;
  }
  return sum + sign * term;
}
export interface StepCheck { text: string; start: number; claimed: number; computed: number; ok: boolean }
export function checkSteps(text: string): StepCheck[] {
  return Array.from(text.matchAll(EQ), (m) => {
    const readings = [true, false].map((pct) => ({ computed: calc(m[1]!, pct), claimed: value(m[2]!, pct) }));
    const ok = readings.find((r) => Math.abs(r.computed - r.claimed) < 1e-9 * Math.max(1, Math.abs(r.claimed)));
    const shown = ok ?? readings[1]!;
    return { text: m[0], start: m.index!, claimed: shown.claimed, computed: shown.computed, ok: !!ok };
  });
}

// The extraction recordings: each direct prompt (c0s0) beside its reasoning-first twin (c1s0)
export const FIELDS = ["category", "amount", "currency", "urgent"] as const;
/** Lesson 5's scoring: the answer's JSON (last {…} block), no field right if it breaks the schema. */
export const fieldsRight = (out: string, ticket: number) => scoreFields(readJson(out).value, TICKETS[ticket]!.gold);
export interface Pair { combo: string; ticket: number; sample: number; direct: { out: string; et: number; ms: number }; reasoning: { out: string; et: number; ms: number } }
export function pairs(model: ModelName): Pair[] {
  const runs = X.runs[model];
  return Object.keys(runs).sort().filter((c) => c.endsWith("c0s0")).flatMap((c) => {
    const a = runs[c]!, b = runs[c.slice(0, 4) + "c1s0"]!;
    return a.out.map((out, i) => ({
      combo: c.slice(0, 4), ticket: Math.floor(i / 4), sample: i % 4,
      direct: { out, et: a.et[i]!, ms: a.ms[i]! }, reasoning: { out: b.out[i]!, et: b.et[i]!, ms: b.ms[i]! },
    }));
  });
}
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b), h = s.length / 2; return s.length % 2 ? s[Math.floor(h)]! : (s[h - 1]! + s[h]!) / 2; };
/** Per field over all 128 pairs: right direct, right reasoning first, gained, lost; and the cost of each prompt. */
export function compareStats(model: ModelName) {
  const ps = pairs(model);
  const scored = ps.map((p) => [fieldsRight(p.direct.out, p.ticket), fieldsRight(p.reasoning.out, p.ticket)] as const);
  const fields = FIELDS.map((_, j) => ({
    direct: scored.filter(([a]) => a[j]).length,
    reasoning: scored.filter(([, b]) => b[j]).length,
    gained: scored.filter(([a, b]) => !a[j] && b[j]).length,
    lost: scored.filter(([a, b]) => a[j] && !b[j]).length,
  }));
  const side = (k: "direct" | "reasoning") => ({ tokens: ps.reduce((s, p) => s + p[k].et, 0) / ps.length, ms: median(ps.map((p) => p[k].ms)) });
  return { n: ps.length, fields, direct: side("direct"), reasoning: side("reasoning") };
}
