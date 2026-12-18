/** Dense retrieval in the browser, the same as scripts/make-m09-lesson-data.py and the lesson's Python exercise: the
 *  stored all-MiniLM-L6-v2 vectors (scripts/make-m09-embeddings.mjs, int8 codes with one scale per vector, unit length
 *  again after decoding), cosine = dot product, ties broken by the fixed shuffle. labs.test.tsx pins it to the
 *  recorded rankings; dense.test.ts checks that the live model embeds a typed question like the stored one. */
import emb from "./embeddings.json";
import { M09, N_DOCS } from "./lesson";
import { rankOf, rankOrder } from "./bm25";

export interface DenseRow { goldRank: number; top: number[]; topScores: number[]; goldScore: number; unseen: boolean }
export interface NoAnswerRow { q: string; doc: number; top: number[]; topScores: number[]; srcRank: number }
export const DENSE = (M09 as unknown as {
  dense: { model: string; maxWordPieces: number; docPieces: number[]; readChars: number[]; rows: DenseRow[]; noAnswer: NoAnswerRow[] };
}).dense;

const E = emb as unknown as { dim: number; docs: string; queries: string; noAnswer: string };
export const DIM = E.dim;

function decode(b64: string): Float64Array[] {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const codes = new Int8Array(bytes.buffer);
  const rows: Float64Array[] = [];
  for (let i = 0; i < codes.length; i += DIM) {
    const r = Float64Array.from(codes.subarray(i, i + DIM));
    const n = Math.sqrt(r.reduce((s, x) => s + x * x, 0)) || 1;
    rows.push(r.map((x) => x / n));
  }
  return rows;
}

let cache: { docs: Float64Array[]; queries: Float64Array[]; noAnswer: Float64Array[] } | undefined;
/** The decoded vectors, built once on first use. */
export function vectors() {
  return (cache ??= { docs: decode(E.docs), queries: decode(E.queries), noAnswer: decode(E.noAnswer) });
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let j = 0; j < DIM; j++) s += a[j]! * b[j]!;
  return s;
};
/** Cosine of a unit query vector with every paragraph. */
export const cosines = (qv: ArrayLike<number>) => vectors().docs.map((d) => dot(qv, d));
export const denseScores = (qi: number) => cosines(vectors().queries[qi]!);
export { rankOf, rankOrder };

export const BM25_RANKS = (M09 as unknown as { bm25: { rows: { goldRank: number }[] } }).bm25.rows.map((r) => r.goldRank);
export const DENSE_RANKS = DENSE.rows.map((r) => r.goldRank);

/** Paragraphs longer than the model reads (256 word pieces with [CLS] and [SEP]). */
export const isCut = (doc: number) => DENSE.docPieces[doc]! > DENSE.maxWordPieces;
export const N = N_DOCS;
