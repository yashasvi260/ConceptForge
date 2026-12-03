/** Lesson 2's arithmetic in TypeScript: the stored MiniLM vectors, TF-IDF built from the texts, cosine kNN and
 *  neighbour-label agreement. Same formulas as the Python exercises (deep/py/embed-docs), so the labs and the
 *  exercises print the same numbers. */
import { M07, Y } from "./lesson";

const N = Y.length;

function unit(rows: Float64Array[]): Float64Array[] {
  return rows.map((r) => {
    const n = Math.sqrt(r.reduce((s, x) => s + x * x, 0)) || 1;
    return r.map((x) => x / n);
  });
}

let minilm: Float64Array[] | undefined;
/** The 540 MiniLM vectors (stored as int8 with one scale), unit length again after decoding. */
export function minilmVectors(): Float64Array[] {
  if (minilm) return minilm;
  const v = M07.vectors;
  const bytes = Uint8Array.from(atob(v.int8_b64), (c) => c.charCodeAt(0));
  const q = new Int8Array(bytes.buffer);
  const rows: Float64Array[] = [];
  for (let i = 0; i < N; i++) rows.push(Float64Array.from(q.subarray(i * v.dim, (i + 1) * v.dim), (x) => x * v.scale));
  return (minilm = unit(rows));
}

/** scikit-learn's default tokens: runs of 2+ word characters, lowercased. */
export const tokens = (s: string): string[] => s.toLowerCase().match(/\b\w\w+\b/gu) ?? [];

let tfidf: { rows: Float64Array[]; vocab: string[] } | undefined;
/** TF-IDF of the 540 texts: sublinear tf (1 + ln count), smoothed idf (ln((1+N)/(1+df)) + 1), rows L2-normalised.
 *  No stop-word list, so it matches the exercise (and scikit-learn's TfidfVectorizer(sublinear_tf=True)). */
export function tfidfVectors(): { rows: Float64Array[]; vocab: string[] } {
  if (tfidf) return tfidf;
  const docs = M07.texts.map(tokens);
  const vocab = [...new Set(docs.flat())].sort();
  const ix = new Map(vocab.map((w, i) => [w, i]));
  const df = new Float64Array(vocab.length);
  const counts = docs.map((d) => {
    const c = new Map<number, number>();
    for (const w of d) {
      const j = ix.get(w)!;
      c.set(j, (c.get(j) ?? 0) + 1);
    }
    for (const j of c.keys()) df[j]! += 1;
    return c;
  });
  const idf = Array.from(df, (f) => Math.log((1 + N) / (1 + f)) + 1);
  const rows = counts.map((c) => {
    const r = new Float64Array(vocab.length);
    for (const [j, n] of c) r[j] = (1 + Math.log(n)) * idf[j]!;
    return r;
  });
  return (tfidf = { rows: unit(rows), vocab });
}

export type Method = "minilm" | "tfidf";
export const rowsFor = (m: Method): Float64Array[] => (m === "minilm" ? minilmVectors() : tfidfVectors().rows);

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
}

/** The k nearest other queries to query i by cosine (rows are unit length), most similar first; ties keep index order. */
export function neighbours(rows: Float64Array[], i: number, k = 10): { j: number; sim: number }[] {
  return rows
    .map((r, j) => ({ j, sim: j === i ? -Infinity : dot(rows[i]!, r) }))
    .sort((a, b) => b.sim - a.sim || a.j - b.j)
    .slice(0, k);
}

const agreeCache = new Map<Method, number[]>();
/** For every query, the share of its 10 nearest neighbours with the same intent. */
export function agreementByQuery(m: Method): number[] {
  const hit = agreeCache.get(m);
  if (hit) return hit;
  const rows = rowsFor(m);
  const out = rows.map((_, i) => neighbours(rows, i).filter(({ j }) => Y[j] === Y[i]).length / 10);
  agreeCache.set(m, out);
  return out;
}

const simCache = new Map<Method, { same: number[]; diff: number[] }>();
/** Cosine similarity of every pair of queries, split into same-intent and different-intent pairs. */
export function pairSims(m: Method): { same: number[]; diff: number[] } {
  const hit = simCache.get(m);
  if (hit) return hit;
  const rows = rowsFor(m);
  const same: number[] = [];
  const diff: number[] = [];
  for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) (Y[i] === Y[j] ? same : diff).push(dot(rows[i]!, rows[j]!));
  const r = { same, diff };
  simCache.set(m, r);
  return r;
}
