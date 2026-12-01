/** Typed access to Module 06's recorded results (scripts/make-m06-lesson-data.mjs), and the arithmetic the labs share. */
import { softmax } from "../classifier";
import raw from "./m06.json";

export interface SweepRow { C: number; train: number; val: number; test: number }
interface Fit { params: number; dim: number; head_params: number; sweep: SweepRow[]; best: SweepRow; ms: number; centroid: { val: number; test: number } }
export interface LlmRun {
  out: string[];
  first?: string[];
  pred: number[];
  lp?: (number | null)[][];
  p_answer?: number[];
  ms: number;
  prompt_tokens: number;
  output_tokens: number;
}
type Split = "train" | "val" | "test";
export type Wording = "names" | "template" | "descriptions";
interface FlanRun { model: string; params: number; test: number; unparsed: number; pred: number[]; distinct_outputs: number; ms: number }
export const M06 = raw as unknown as {
  source: string;
  totals: { train: number; test: number; intents: number };
  dropped_in_test: number;
  labels: { id: string; source: string; description: string }[];
  texts: Record<Split, string[]>;
  y: Record<Split, number[]>;
  vectors: { dim: number; scale: number; int8_b64: string };
  minilm: Fit & { val_probs: number[][]; test_probs: number[][] };
  mpnet: Fit & { pred: number[] };
  tfidf: { features: number; sweep: SweepRow[]; best: SweepRow; ms: number; pred: number[] };
  bert: { model: string; params: number; labels: number; head_params: number; test_77: number; test_10: number; pred: number[]; ms: number };
  zero_shot: Record<"minilm" | "mpnet", Record<Wording, { texts: string[]; val: number; test: number; pred: number[] }>>;
  nli: { params: number; ms: number; names: { val: number; test: number }; descriptions: { val: number; test: number } };
  flan: { small: FlanRun; base: FlanRun };
  majority: number;
  budget: { n: number; minilm: { mean: number; min: number; max: number }; tfidf: { mean: number; min: number; max: number } }[];
  prompts: Record<string, string>;
  llm: Record<string, Record<string, LlmRun>>;
};

export const IDS = M06.labels.map((l) => l.id);
export const Y = M06.y;
export const GEMMA = "gemma4:12b";
export const QWEN = "qwen2.5-coder:1.5b";
export const fmt = (n: number) => n.toLocaleString("en-US");
export const pct = (p: number, d = 1) => `${(p * 100).toFixed(d)}%`;
const arg = (r: number[]) => r.indexOf(Math.max(...r));

const llm = (m: string, k: string) => M06.llm[m]![k]!;
/** Every method's test predictions, in one place. */
export const METHODS: { id: string; label: string; pred: number[]; ms: number; params: string }[] = [
  { id: "tfidf", label: "TF-IDF + head", pred: M06.tfidf.pred, ms: M06.tfidf.ms, params: `${fmt(M06.tfidf.features)} features` },
  { id: "zs", label: "Zero-shot MiniLM", pred: M06.zero_shot.minilm.descriptions.pred, ms: M06.minilm.ms, params: fmt(M06.minilm.params) },
  { id: "minilm", label: "MiniLM + head", pred: M06.minilm.test_probs.map(arg), ms: M06.minilm.ms, params: fmt(M06.minilm.params) },
  { id: "mpnet", label: "mpnet + head", pred: M06.mpnet.pred, ms: M06.mpnet.ms, params: fmt(M06.mpnet.params) },
  { id: "bert", label: "BERT-Banking77", pred: M06.bert.pred, ms: M06.bert.ms, params: fmt(M06.bert.params) },
  { id: "gemma", label: "gemma4:12b prompt", pred: llm(GEMMA, "letters/test").pred, ms: llm(GEMMA, "letters/test").ms, params: "12B (GPU)" },
];
export const method = (id: string) => METHODS.find((m) => m.id === id)!;

export const acc = (pred: number[], y: number[] = Y.test) => pred.filter((p, i) => p === y[i]).length / y.length;
export function confusion(pred: number[], y: number[] = Y.test, n = 10): number[][] {
  const m = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  pred.forEach((p, i) => { if (p >= 0) m[y[i]!]![p]!++; });
  return m;
}
export function prf(cm: number[][], k: number) {
  const tp = cm[k]![k]!;
  const predicted = cm.reduce((a, r) => a + r[k]!, 0);
  const actual = cm[k]!.reduce((a, b) => a + b, 0);
  const p = predicted ? tp / predicted : 0;
  const r = actual ? tp / actual : 0;
  return { tp, fp: predicted - tp, fn: actual - tp, p, r, f1: p + r ? (2 * p * r) / (p + r) : 0 };
}
export function wilson(c: number, n: number, z = 1.96): [number, number] {
  const p = c / n;
  const d = 1 + (z * z) / n;
  const m = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [m - h, m + h];
}
/** Log-scores for calibration: log-probabilities for the LLMs (missing letters get that query's lowest), logs for the head. */
export function scores(id: string, split: "val" | "test"): number[][] {
  if (id === "minilm") return M06.minilm[`${split}_probs`].map((r) => r.map((p) => Math.log(Math.max(p, 1e-6))));
  return llm(id, `letters/${split}`).lp!.map((r) => {
    const lo = Math.min(...r.filter((x): x is number => x !== null));
    return r.map((x) => x ?? lo);
  });
}
export const probsAt = (z: number[][], T: number) => z.map((r) => softmax(r.map((v) => v / T)));
export const topOf = (p: number[][], y: number[]) => p.map((r, i) => ({ conf: Math.max(...r), ok: arg(r) === y[i] }));
export interface CalBin { lo: number; n: number; conf: number; acc: number }
export function bins(top: { conf: number; ok: boolean }[], n = 10): CalBin[] {
  return Array.from({ length: n }, (_, k) => {
    const m = top.filter((t) => Math.min(n - 1, Math.floor(t.conf * n)) === k);
    return { lo: k / n, n: m.length, conf: m.reduce((a, t) => a + t.conf, 0) / (m.length || 1), acc: m.filter((t) => t.ok).length / (m.length || 1) };
  }).filter((b) => b.n > 0);
}
export const ece = (top: { conf: number; ok: boolean }[]) => bins(top).reduce((a, b) => a + (b.n / top.length) * Math.abs(b.acc - b.conf), 0);
export const nll = (p: number[][], y: number[]) => p.reduce((a, r, i) => a - Math.log(Math.max(r[y[i]!]!, 1e-12)), 0) / y.length;
export function mcnemar(a: number[], b: number[], y: number[] = Y.test): { onlyA: number; onlyB: number; p: number } {
  let onlyA = 0;
  let onlyB = 0;
  y.forEach((t, i) => { if (a[i] === t && b[i] !== t) onlyA++; if (a[i] !== t && b[i] === t) onlyB++; });
  const n = onlyA + onlyB;
  let term = 0.5 ** n;
  let sum = 0;
  for (let i = 0; i <= Math.min(onlyA, onlyB); i++) { sum += term; term *= (n - i) / (i + 1); }
  return { onlyA, onlyB, p: n ? Math.min(1, 2 * sum) : 1 };
}
let cachedVectors: Float64Array[] | null = null;
/** The 1,000 MiniLM vectors, decoded once (train 0–399, validation 400–599, test 600–999). */
export function vectors(): Float64Array[] {
  if (cachedVectors) return cachedVectors;
  const s = atob(M06.vectors.int8_b64);
  const d = M06.vectors.dim;
  cachedVectors = Array.from({ length: s.length / d }, (_, i) => Float64Array.from({ length: d }, (_, j) => (((s.charCodeAt(i * d + j) << 24) >> 24) * M06.vectors.scale)));
  return cachedVectors;
}
