/** Lesson 5 (structured): the 8-ticket extraction recordings read three ways, checked against the schema, and the
 *  schema's mask replayed over the recorded token probabilities. Same rules as the exercise and deep/worked/structured.py. */
import { M08, type ModelName } from "./lesson";

export interface Gold { category: string; amount: number | null; currency: string | null; urgent: boolean }
type Schema = { type?: string | string[]; enum?: unknown[]; properties?: Record<string, Schema>; required?: string[] };
/** One recorded step: the token written, its log-probability and the model's top 5 (token, log-probability). */
export type Step = [string, number, [string, number][]];

export const X = M08.extraction;
export const SCHEMA = X.task.schema as Schema;
export const WITH_REASONING: Schema = { ...SCHEMA, properties: { reasoning: { type: "string" }, ...SCHEMA.properties } };
export const TICKETS = X.task.tickets as { id: string; text: string; gold: Gold }[];

function parse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
export type How = "as written" | "fence removed" | "last block" | null;
/** The answer's JSON and how it was found (see deep/py/structured/p1.solution.py). */
export function readJson(output: string): { value: unknown; how: How } {
  let x = parse(output);
  if (x !== undefined) return { value: x, how: "as written" };
  x = parse(output.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, ""));
  if (x !== undefined) return { value: x, how: "fence removed" };
  const end = output.lastIndexOf("}");
  let depth = 0;
  for (let i = end; i >= 0; i--) {
    depth += output[i] === "}" ? 1 : output[i] === "{" ? -1 : 0;
    if (output[i] === "{" && depth === 0) {
      x = parse(output.slice(i, end + 1));
      return x === undefined ? { value: undefined, how: null } : { value: x, how: "last block" };
    }
  }
  return { value: undefined, how: null };
}

function hasType(x: unknown, t: string): boolean {
  if (t === "number") return typeof x === "number";
  if (t === "integer") return Number.isInteger(x);
  if (t === "null") return x === null;
  if (t === "array") return Array.isArray(x);
  if (t === "object") return typeof x === "object" && x !== null && !Array.isArray(x);
  return typeof x === t;
}
/** Every way x breaks the schema, as "path: what is wrong" (see p2). */
export function problems(x: unknown, schema: Schema = SCHEMA, path = "$"): string[] {
  if (x === undefined) return [`${path}: no JSON found`];
  if (schema.type !== undefined) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    if (!types.some((t) => hasType(x, t))) return [`${path}: ${JSON.stringify(x)} is not ${types.join(" or ")}`];
  }
  if (schema.enum && !schema.enum.includes(x)) return [`${path}: ${JSON.stringify(x)} is not one of ${schema.enum.join(", ")}`];
  const found: string[] = [];
  if (hasType(x, "object")) {
    const o = x as Record<string, unknown>;
    for (const k of schema.required ?? []) if (!(k in o)) found.push(`${path}: ${k} is missing`);
    for (const [k, sub] of Object.entries(schema.properties ?? {})) if (k in o) found.push(...problems(o[k], sub, `${path}.${k}`));
  }
  return found;
}

/** Fields of x that match the ticket's answer: 0 if x breaks the schema. */
export function fieldsRight(x: unknown, g: Gold): boolean[] {
  if (problems(x).length) return [false, false, false, false];
  const o = x as Gold;
  return [
    o.category === g.category,
    o.amount === null || g.amount === null ? o.amount === g.amount : Math.abs(o.amount - g.amount) < 0.01,
    (o.currency?.toUpperCase() ?? null) === g.currency,
    o.urgent === g.urgent,
  ];
}

// The schema's prefix test (see p3): each part of the answer is a list of (partly written, whole) patterns.
const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
type Alt = [RegExp, RegExp];
const alt = (partial: string, whole: string): Alt => [new RegExp(`^(?:${partial})$`, "s"), new RegExp(`^(?:${whole})`, "s")];
const word = (w: string): Alt => alt(Array.from({ length: w.length }, (_, i) => esc(w.slice(0, i + 1))).join("|") || "(?!)", esc(w));
function alternatives(sub: Schema): Alt[] {
  const types = sub.type === undefined ? [] : Array.isArray(sub.type) ? sub.type : [sub.type];
  const words = sub.enum ? sub.enum.map((e) => JSON.stringify(e)) : ([["boolean", "true"], ["boolean", "false"], ["null", "null"]] as const).filter(([t]) => types.includes(t)).map(([, w]) => w);
  const alts = words.map(word);
  if (types.includes("number")) alts.push(alt(String.raw`-|-?\d+(\.\d*)?`, String.raw`-?\d+(\.\d+)?`));
  if (types.includes("string") && !sub.enum) alts.push(alt(String.raw`"(?:[^"\\]|\\.)*\\?`, String.raw`"(?:[^"\\]|\\.)*"`));
  return alts;
}
const partsCache = new Map<Schema, Alt[][]>();
function partsOf(schema: Schema): Alt[][] {
  if (!partsCache.has(schema)) {
    const parts: Alt[][] = [[word("{")]];
    Object.entries(schema.properties ?? {}).forEach(([k, sub], i) => parts.push([word(i ? "," : "")], [word(JSON.stringify(k))], [word(":")], alternatives(sub)));
    parts.push([word("}")]);
    partsCache.set(schema, parts);
  }
  return partsCache.get(schema)!;
}
/** True while text can still grow into an object that fits the schema, its keys in the schema's order. */
export function canContinue(text: string, schema: Schema = SCHEMA): boolean {
  let s = text;
  for (const part of partsOf(schema)) {
    s = s.replace(/^[ \t\n]+/, "");
    if (!s || part.some(([p]) => p.test(s))) return true;
    const m = part.map(([, w]) => w.exec(s)).find((x) => x);
    if (!m) return false;
    s = s.slice(m[0].length);
  }
  return s.replace(/[ \t\n]+/g, "") === "";
}
/** The model's top tokens after prefix: its own probability, whether the schema allows it, and its share of the allowed. */
export function mask(prefix: string, top: [string, number][], schema: Schema = SCHEMA) {
  const rows = top.map(([t, lp]) => ({ token: t, p: Math.exp(lp), allowed: canContinue(prefix + t, schema) }));
  const z = rows.filter((r) => r.allowed).reduce((s, r) => s + r.p, 0);
  return rows.map((r) => ({ ...r, renormalised: r.allowed && z > 0 ? r.p / z : 0 }));
}

// The recordings: combination keys r<role>f<few-shot>c<reasoning>s<schema>, 32 runs each (ticket × 4 + sample).
export const GROUPS = [
  { id: "c0s0", label: "direct" },
  { id: "c1s0", label: "reasoning first" },
  { id: "c0s1", label: "direct, schema" },
  { id: "c1s1", label: "reasoning first, schema" },
] as const;
export type GroupId = (typeof GROUPS)[number]["id"];
export interface Answer { combo: string; ticket: number; sample: number; out: string; et: number }
export function answers(model: ModelName, group: GroupId): Answer[] {
  return Object.entries(X.runs[model]).filter(([c]) => c.endsWith(group)).flatMap(([combo, r]) => r.out.map((out, i) => ({ combo, ticket: Math.floor(i / 4), sample: i % 4, out, et: r.et[i]! })));
}
export function groupStats(model: ModelName, group: GroupId) {
  const a = answers(model, group), read = a.map((x) => readJson(x.out));
  const right = (xs: Answer[]) => xs.reduce((s, x) => s + fieldsRight(readJson(x.out).value, TICKETS[x.ticket]!.gold).filter(Boolean).length, 0);
  return {
    n: a.length,
    asWritten: read.filter((r) => r.how === "as written").length,
    afterFence: read.filter((r) => r.how === "as written" || r.how === "fence removed").length,
    found: read.filter((r) => r.how).length,
    valid: read.filter((r) => problems(r.value).length === 0).length,
    right0: right(a.filter((x) => x.sample === 0)),
    rightAll: right(a),
    tokens: Math.round(a.reduce((s, x) => s + x.et, 0) / a.length),
  };
}

export const COMBO_LABEL: Record<string, string> = { r0f0c0s1: "direct", r0f1c0s1: "direct, 2 examples", r0f0c1s1: "reasoning first" };
export const schemaFor = (key: string) => (key.startsWith("r0f0c1") ? WITH_REASONING : SCHEMA);
export const stepRuns = (model: ModelName) => Object.keys(X.steps[model]);
/** Steps of a recorded run where the schema ruled out the model's own top choice (see p4). */
export function overrides(model: ModelName, key: string): number[] {
  const steps = X.steps[model][key]!, schema = schemaFor(key);
  const found: number[] = [];
  let text = "";
  steps.forEach(([tok, , top], i) => {
    if (tok !== top[0]![0] && !canContinue(text + top[0]![0], schema)) found.push(i);
    text += tok;
  });
  return found;
}
