/** BM25 in the browser, the same as scripts/make-m09-lesson-data.py and the lesson's Python exercise: the lesson-1
 *  tokeniser and stop list, Lucene's idf, the classic (k1 + 1) tf factor, each distinct query word counted once, ties
 *  broken by the fixed shuffle. labs.test.tsx checks it against the recorded rankings. */
import { M09, N_DOCS } from "./lesson";

export interface GridCell { k1: number; b: number; all: Sums; A: Sums; B: Sums }
/** Sums over questions: divide by 500 (all) or 250 (each half). */
export interface Sums { hit1: number; hit10: number; rr: number }
export interface Bm25Row { goldRank: number; top: number[]; topScores: number[]; tied: number }
export const BM25 = (M09 as unknown as { bm25: { k1: number; b: number; avgdl: number; nTerms: number; K1S: number[]; BS: number[]; grid: GridCell[]; rows: Bm25Row[]; stripS: Sums } }).bm25;

const STOP = new Set(M09.stop);
/** Lower-cased words with stop words removed; repeats kept. */
export const tokens = (text: string) => (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((t) => !STOP.has(t));
/** Distinct query words in sorted order, as Python's sorted(set(...)) gives them (sums then add in the same order). */
export const queryTerms = (text: string) => [...new Set(tokens(text))].sort();

const DOC_TOKENS = M09.docs.map((d) => tokens(d.text));
export const DOC_LEN = DOC_TOKENS.map((t) => t.length);
export const AVGDL = DOC_LEN.reduce((a, b) => a + b, 0) / N_DOCS;
/** term -> postings: [doc, tf] in document order. */
export const INDEX = new Map<string, [number, number][]>();
DOC_TOKENS.forEach((toks, i) => {
  const counts = new Map<string, number>();
  for (const t of toks) counts.set(t, (counts.get(t) ?? 0) + 1);
  for (const [t, tf] of counts) {
    const p = INDEX.get(t);
    if (p) p.push([i, tf]);
    else INDEX.set(t, [[i, tf]]);
  }
});

export const df = (t: string) => INDEX.get(t)?.length ?? 0;
/** Lucene's idf: never negative. */
export const idf = (t: string) => Math.log(1 + (N_DOCS - df(t) + 0.5) / (df(t) + 0.5));
/** Robertson and Spärck Jones's original idf, negative for words in more than half the documents. */
export const idfRobertson = (dfv: number, n = N_DOCS) => Math.log((n - dfv + 0.5) / (dfv + 0.5));
/** The tf part: saturates as tf grows (k1), divided by more for long documents (b). */
export const tfPart = (tf: number, len: number, k1: number, b: number) => (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * len) / AVGDL));
export const tfOf = (t: string, doc: number) => INDEX.get(t)?.find(([i]) => i === doc)?.[1] ?? 0;

export function bm25Scores(question: string, k1 = BM25.k1, b = BM25.b): number[] {
  const scores = new Array<number>(N_DOCS).fill(0);
  for (const t of queryTerms(question)) {
    const w = idf(t);
    for (const [i, tf] of INDEX.get(t) ?? []) scores[i]! += w * tfPart(tf, DOC_LEN[i]!, k1, b);
  }
  return scores;
}

const POS = new Map(M09.tiebreak.map((d, i) => [d, i]));
const pos = (i: number) => POS.get(i)!;
export const rankOrder = (scores: number[]) => scores.map((_, i) => i).sort((a, c) => scores[c]! - scores[a]! || pos(a) - pos(c));
export function rankOf(scores: number[], doc: number): number {
  let r = 1;
  scores.forEach((x, i) => {
    if (x > scores[doc]! || (x === scores[doc]! && pos(i) < pos(doc))) r++;
  });
  return r;
}

export const cell = (k1: number, b: number) => {
  const c = BM25.grid.find((g) => g.k1 === k1 && g.b === b);
  if (!c) throw new Error(`no grid cell k1=${k1} b=${b}`);
  return c;
};
