/** Typed access to Module 09's lesson data (scripts/make-m09-lesson-data.py) and the metric arithmetic the labs share.
 *  Same definitions as the lesson's Python exercises; labs.test.tsx checks them against the worked tables. */
import raw from "./lesson.json";

export interface Doc { title: string; para: number; text: string }
export interface Query {
  qid: string;
  q: string;
  /** Index of the paragraph SQuAD wrote the question from. */
  gold: number;
  answers: string[];
  /** Other paragraphs holding an answer's text: our looser judgment (grade 1; gold is grade 2). */
  loose: number[];
  /** Rank of the gold paragraph under word overlap, ties broken by the fixed shuffle. */
  goldRank: number;
  looseRanks: number[];
  top: number[];
  topScores: number[];
  goldScore: number;
  qWords: number;
  /** Paragraphs scoring above the gold one, and level with it (gold included). */
  above: number;
  tied: number;
}

export const M09 = raw as unknown as { source: string; licence: string; stop: string[]; tiebreak: number[]; nDocs: number; docs: Doc[]; queries: Query[] };
export const N_DOCS = M09.nDocs;
export const QUERIES = M09.queries;

/** "Warsaw ¶3": paragraphs are numbered from 1 for readers (the data counts from 0). */
export const docName = (i: number) => `${M09.docs[i]!.title} ¶${M09.docs[i]!.para + 1}`;

// ---- Metrics for one ranking. `grades[r]` is the grade of the document at rank r + 1 (0 = not relevant). ----

/** Relevant documents in the top k over all relevant documents (retrieved or not). */
export const recallAt = (grades: number[], k: number, totalRelevant: number) =>
  totalRelevant === 0 ? 0 : grades.slice(0, k).filter((g) => g > 0).length / totalRelevant;
export const precisionAt = (grades: number[], k: number) => grades.slice(0, k).filter((g) => g > 0).length / k;
export function reciprocalRank(grades: number[]): number {
  const i = grades.findIndex((g) => g > 0);
  return i < 0 ? 0 : 1 / (i + 1);
}
export function averagePrecision(grades: number[], totalRelevant: number): number {
  if (totalRelevant === 0) return 0;
  let hits = 0, sum = 0;
  grades.forEach((g, i) => {
    if (g > 0) sum += ++hits / (i + 1);
  });
  return sum / totalRelevant;
}
export const dcg = (gains: number[]) => gains.reduce((s, g, i) => s + g / Math.log2(i + 2), 0);
/** `judged` lists the grades of EVERY judged relevant document, including those never retrieved. */
export function ndcgAt(grades: number[], k: number, judged: number[]): number {
  const ideal = dcg([...judged].sort((a, b) => b - a).slice(0, k));
  return ideal > 0 ? dcg(grades.slice(0, k)) / ideal : 0;
}

// ---- Rankers over all 500 questions, judged by the gold paragraph only. ----

export type TieMode = "against" | "shuffle" | "for";
export const TIE_LABEL: Record<TieMode, string> = { against: "against the gold", shuffle: "fixed shuffle", for: "for the gold" };
export const goldRank = (q: Query, mode: TieMode) => (mode === "against" ? q.above + q.tied : mode === "for" ? q.above + 1 : q.goldRank);

export interface Summary { hitAt: number; mrr: number; ndcg10: number }
export function summarise(ranks: number[], k: number): Summary {
  const n = ranks.length;
  return {
    hitAt: ranks.filter((r) => r <= k).length / n,
    mrr: ranks.reduce((s, r) => s + 1 / r, 0) / n,
    ndcg10: ranks.reduce((s, r) => s + (r <= 10 ? 1 / Math.log2(r + 1) : 0), 0) / n,
  };
}
export const overlap = (mode: TieMode, k: number) => summarise(QUERIES.map((q) => goldRank(q, mode)), k);
/** A random order, in expectation: the gold paragraph is equally likely at every rank. */
export function randomExpected(k: number): Summary {
  let h = 0, d = 0;
  for (let r = 1; r <= N_DOCS; r++) h += 1 / r;
  for (let r = 1; r <= 10; r++) d += 1 / Math.log2(r + 1);
  return { hitAt: Math.min(k, N_DOCS) / N_DOCS, mrr: h / N_DOCS, ndcg10: d / N_DOCS };
}

/** Wilson score interval for a proportion (95% by default), as in Module 08 lesson 9. */
export function wilson(hits: number, n: number, z = 1.959964): [number, number] {
  if (n === 0) return [0, 1];
  const p = hits / n, z2 = z * z, den = 1 + z2 / n;
  const centre = (p + z2 / (2 * n)) / den;
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / den;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

/** Questions featured in the labs: the worked example first, then cases worth reading. */
export const FEATURED = [
  "What year did King Sigismund III Vasa move his court to Warsaw?",
  "On what river does Warsaw stand?",
  "How many species of trees can be found in the Amazon rainforest?",
  "What was the name of France's primary colony in the New World?",
  "How many prime numbers exist?",
].map((t) => {
  const i = QUERIES.findIndex((q) => q.q === t);
  if (i < 0) throw new Error(`featured question missing: ${t}`);
  return i;
});
