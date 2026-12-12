/** Lesson 8 (chaining): gemma4:12b's recorded two-step chain, the checks between the steps run on every recorded
 *  extraction answer, and a tree-of-thought style search on the game of 24 with a rule-based scorer.
 *  Same rules as the exercise and deep/worked/chaining.py, chaining-search.py. */
import type { ModelName } from "./lesson";
import { agreement, FIELDS, read, type Read, TRUTH } from "./selfConsistency";
import { TICKETS, X } from "./structured";

export const CHAIN = X.chain;
export const STEP2 = X.task.chain.step2;
/** Step 1 of the chain is the extraction prompt with a system role, 2 examples and the schema. */
export const STEP1_COMBO = "r1f1c0s1";

const WORDS: Record<string, number> = {};
"zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ").forEach((w, i) => (WORDS[w] = i));
"twenty thirty forty fifty sixty seventy eighty ninety".split(" ").forEach((w, i) => (WORDS[w] = 10 * (i + 2)));
/** The numbers a text writes in digits ("15,000") or in words ("two thousand five hundred"). */
export function numbers(text: string): Set<number> {
  const found = new Set<number>();
  let total = 0, cur = 0, words = false;
  for (const tok of [...(text.toLowerCase().match(/\d[\d,]*(?:\.\d+)?|[a-z]+/g) ?? []), ""]) {
    if (tok in WORDS) [cur, words] = [cur + WORDS[tok]!, true];
    else if (words && (tok === "hundred" || tok === "thousand")) [total, cur] = tok === "hundred" ? [total, cur * 100] : [total + cur * 1000, 0];
    else {
      if (words) found.add(total + cur);
      [total, cur, words] = [0, 0, false];
      if (/^\d/.test(tok)) found.add(Number(tok.replace(/,/g, "")));
    }
  }
  return found;
}
const CUES: Record<string, RegExp> = { GBP: /£|\bpounds?\b|\bgbp\b/, USD: /\$|\bdollars?\b|\busd\b/, EUR: /€|\beuros?\b|\beur\b/, INR: /₹|\brupees?\b|\binr\b/ };
/** The currency codes a text names, by code, symbol or word. */
export const currencies = (text: string) => new Set(Object.keys(CUES).filter((c) => CUES[c]!.test(text.toLowerCase())));

export type Problem = "unreadable" | "amount not in the message" | "currency not in the message";
/** The checks between the steps: the answer can be read, and its amount and currency are in the message. */
export function check(message: string, x: Read): Problem[] {
  if (x === null) return ["unreadable"];
  const named = currencies(message), found: Problem[] = [];
  if (named.size ? x[1] === null || !numbers(message).has(x[1]) : x[1] !== null) found.push("amount not in the message");
  if (named.size ? x[2] === null || !named.has(x[2]) : x[2] !== null) found.push("currency not in the message");
  return found;
}
export type ReplyProblem = "amount missing" | "a number not in the message" | "not two sentences";
/** The checks on the reply: it repeats the amount, adds no number of its own, and is two sentences long. */
export function replyCheck(reply: string, message: string, x: NonNullable<Read>): ReplyProblem[] {
  const said = numbers(reply), inMessage = numbers(message), found: ReplyProblem[] = [];
  if (x[1] !== null && !said.has(x[1])) found.push("amount missing");
  if ([...said].some((n) => !inMessage.has(n))) found.push("a number not in the message");
  if (reply.trim().split(/(?<=[.!?])\s+/).filter(Boolean).length !== 2) found.push("not two sentences");
  return found;
}

/** The template with each {slot} replaced in one pass; an error if the slots and the values differ. */
export function fill(template: string, values: Record<string, string>): string {
  const slots = new Set(Array.from(template.matchAll(/\{(\w+)\}/g), (m) => m[1]!));
  if (slots.size !== Object.keys(values).length || ![...slots].every((s) => s in values)) throw new Error(`slots ${[...slots]}, values ${Object.keys(values)}`);
  return template.replace(/\{(\w+)\}/g, (_, k: string) => values[k]!);
}
/** Step 1's values written back as compact JSON, in the schema's key order. */
export const compact = (x: NonNullable<Read>) => JSON.stringify(Object.fromEntries(FIELDS.map((f, j) => [f, x[j]])));
export const step2Prompt = (message: string, x: NonNullable<Read>) => fill(STEP2, { ticket: message, json: compact(x) });

/** One ticket through the chain, with step 1 answered by a model's recorded run of the step-1 prompt. */
export function chainCase(model: ModelName, ticket: number) {
  const t = TICKETS[ticket]!, out = X.runs[model][STEP1_COMBO]!.out[ticket * 4]!, x = read(out), problems = check(t.text, x);
  const prompt = x && !problems.length ? step2Prompt(t.text, x) : null;
  const k = prompt === null ? -1 : CHAIN.prompts.indexOf(prompt);
  const reply = k >= 0 ? CHAIN.replies[k]! : null;
  return {
    ticket: t, out, x, problems, prompt, reply, replyProblems: reply && x ? replyCheck(reply, t.text, x) : null,
    wrong: FIELDS.filter((_, j) => x === null || x[j] !== TRUTH[ticket]![j]),
    tokens: model === CHAIN.model ? CHAIN.tokens[ticket]! : null, ms: model === CHAIN.model ? CHAIN.ms[ticket]! : null,
  };
}

/** Every temperature-0 answer of a model (16 prompts × 8 tickets) with the checks' verdict and lesson 7's agreement. */
export function gateRows(model: ModelName) {
  const runs = X.runs[model];
  return Object.keys(runs).sort().flatMap((combo) => TICKETS.map((t, i) => {
    const outs = runs[combo]!.out.slice(i * 4, i * 4 + 4), answers = outs.map(read), x = answers[0]!;
    return {
      combo, ticket: i, x, problems: check(t.text, x),
      disagree: x === null || FIELDS.some((_, j) => agreement(x, answers.slice(1), j) < 3),
      wrongFields: FIELDS.filter((_, j) => x === null || x[j] !== TRUTH[i]![j]),
    };
  }));
}
export type Gate = { checks: boolean; agreement: boolean };
/** What a gate does to a model's 128 answers: stopped and passed, each split into right and wrong. */
export function gateStats(model: ModelName, gate: Gate) {
  const rows = gateRows(model).map((r) => ({ ...r, stop: (gate.checks && r.problems.length > 0) || (gate.agreement && r.disagree), wrong: r.wrongFields.length > 0 }));
  return {
    rows, answers: rows.length, wrong: rows.filter((r) => r.wrong).length,
    wrongStopped: rows.filter((r) => r.stop && r.wrong).length, rightStopped: rows.filter((r) => r.stop && !r.wrong).length,
    wrongPassed: rows.filter((r) => !r.stop && r.wrong).length, rightPassed: rows.filter((r) => !r.stop && !r.wrong).length,
  };
}

// ---- Tree-of-thought style search on the game of 24 (rules instead of a model) ----
export type Step = [number, "+" | "-" | "*" | "/", number, number];
export type State = { nums: number[]; path: Step[] };
/** Every way to replace two numbers by their sum, product, difference or quotient (the Python's order). */
export function moves(nums: number[]): { nums: number[]; step: Step }[] {
  const out: { nums: number[]; step: Step }[] = [];
  for (let i = 0; i < nums.length; i++) {
    for (let j = i + 1; j < nums.length; j++) {
      const a = nums[i]!, b = nums[j]!, rest = nums.filter((_, k) => k !== i && k !== j);
      const ops: [number, Step[1], number, number | null][] = [[a, "+", b, a + b], [a, "*", b, a * b], [a, "-", b, a - b], [b, "-", a, b - a], [a, "/", b, b ? a / b : null], [b, "/", a, a ? b / a : null]];
      for (const [x, op, y, v] of ops) if (v !== null) out.push({ nums: [...rest, v].sort((p, q) => p - q), step: [x, op, y, v] });
    }
  }
  return out;
}
export const is24 = (x: number) => Math.abs(x - 24) < 1e-6;
/** The scorer: two numbers or fewer, 1 if they can still make 24 else 0; three, minus the distance nearest 24. */
export function value(nums: number[]): number {
  if (nums.length === 1) return is24(nums[0]!) ? 1 : 0;
  if (nums.length === 2) return moves(nums).some((m) => is24(m.nums[0]!)) ? 1 : 0;
  return -Math.min(...nums.map((x) => Math.abs(x - 24)));
}
const key = (nums: number[]) => nums.map((x) => x.toFixed(6)).join(" ");
/** Keep the b best-scored new states after each of 3 steps. levels[s] lists every new state of step s+1 best first. */
export function search(numbers: number[], b: number) {
  let level: State[] = [{ nums: [...numbers].sort((p, q) => p - q), path: [] }];
  let scored = 0;
  const levels: (State & { value: number; kept: boolean })[][] = [];
  for (let s = 0; s < 3; s++) {
    const seen = new Map<string, State>();
    for (const st of level) for (const m of moves(st.nums)) if (!seen.has(key(m.nums))) seen.set(key(m.nums), { nums: m.nums, path: [...st.path, m.step] });
    scored += seen.size;
    const ranked = [...seen.values()].map((c) => ({ ...c, value: value(c.nums) })).sort((p, q) => q.value - p.value);
    levels.push(ranked.map((c, k) => ({ ...c, kept: k < b })));
    level = ranked.slice(0, b);
  }
  return { path: level.find((c) => is24(c.nums[0]!))?.path ?? null, scored, levels };
}
const memo = new Map<string, boolean>();
function solvable(nums: number[]): boolean {
  if (nums.length === 1) return is24(nums[0]!);
  const k = nums.map((x) => x.toFixed(9)).join(" ");
  if (!memo.has(k)) memo.set(k, moves(nums).some((m) => solvable(m.nums)));
  return memo.get(k)!;
}
let puzzles: number[][] | null = null;
/** Every set of four numbers from 1 to 13 that can make 24 (1,362 of 1,820). */
export function PUZZLES(): number[][] {
  if (!puzzles) {
    puzzles = [];
    for (let a = 1; a <= 13; a++) for (let b = a; b <= 13; b++) for (let c = b; c <= 13; c++) for (let d = c; d <= 13; d++) if (solvable([a, b, c, d])) puzzles.push([a, b, c, d]);
  }
  return puzzles;
}
const curve = new Map<number, { solved: number; scored: number }>();
/** Over every puzzle: how many the search solves keeping b states per step, and the mean states scored. */
export function breadth(b: number) {
  if (!curve.has(b)) {
    const runs = PUZZLES().map((p) => search(p, b));
    curve.set(b, { solved: runs.filter((r) => r.path).length, scored: runs.reduce((s, r) => s + r.scored, 0) / runs.length });
  }
  return curve.get(b)!;
}
const fmt = (x: number) => (Math.abs(x - Math.round(x)) < 1e-9 ? String(Math.round(x)) : x.toFixed(2).replace(/0+$/, ""));
/** "4 + 7 = 11" */
export const showStep = ([x, op, y, v]: Step) => `${fmt(x)} ${op === "*" ? "×" : op === "/" ? "÷" : op} ${fmt(y)} = ${fmt(v)}`;
export const showNums = (nums: number[]) => nums.map(fmt).join(" ");
