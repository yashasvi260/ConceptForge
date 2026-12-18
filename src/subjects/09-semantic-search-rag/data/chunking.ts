/** Chunking in the browser, the same as scripts/make-m09-lesson-data.py and the lesson's Python exercise: the 10
 *  articles as long texts (paragraphs joined by a newline), fixed word windows with overlap, whole sentences packed up
 *  to a size, SQuAD's paragraphs. A chunk is a hit when it holds a whole answer at its position. labs.test.tsx pins
 *  the chunk and cut counts to the recorded settings. */
import { M09 } from "./lesson";

export interface ChunkSetting {
  id: string; kind: "fixed" | "sentences" | "paragraphs" | "articles"; size: number | null; overlap: number; titled: boolean;
  nChunks: number; words: number; overModel: number; meanWords: number; cut: number;
  /** Per question: [first-hit rank (0 = not in the top 50), within 128, 256, 512, 1024 words (1/0)]. */
  bm25: number[][]; dense: number[][];
}
export const CHUNKING = (M09 as unknown as {
  chunking: { budgets: number[]; titled: string[]; articles: { title: string; words: number }[]; goldSpans: [number, number, number][][]; settings: ChunkSetting[] };
}).chunking;
export const SETTING = new Map(CHUNKING.settings.map((s) => [s.id, s]));

/** [title, text] per article, in order. */
export const ARTICLES: { title: string; text: string; paraStarts: number[] }[] = [];
for (const d of M09.docs) {
  let a = ARTICLES.at(-1);
  if (!a || a.title !== d.title) ARTICLES.push((a = { title: d.title, text: "", paraStarts: [] }));
  if (a.text) a.text += "\n";
  a.paraStarts.push(a.text.length);
  a.text += d.text;
}

export type Span = [number, number];
const wordSpans = (text: string): Span[] => [...text.matchAll(/\S+/g)].map((m) => [m.index!, m.index! + m[0].length]);

export function fixedChunks(text: string, size: number, overlap: number): Span[] {
  const w = wordSpans(text);
  const step = Math.max(1, Math.round(size * (1 - overlap)));
  const out: Span[] = [];
  for (let s0 = 0; s0 < w.length; s0 += step) {
    out.push([w[s0]![0], w[Math.min(s0 + size, w.length) - 1]![1]]);
    if (s0 + size >= w.length) break;
  }
  return out;
}

/** Naive sentences: after . ! or ? followed by whitespace, and at newlines. */
export function sentences(text: string): Span[] {
  const out: Span[] = [];
  for (const line of text.matchAll(/[^\n]+/g)) {
    for (const m of line[0].matchAll(/[^\s][\s\S]*?(?:[.!?](?=\s|$)|$)/g)) out.push([line.index! + m.index!, line.index! + m.index! + m[0].length]);
  }
  return out;
}

export function sentenceChunks(text: string, size: number): Span[] {
  const out: Span[] = [];
  let cur: Span | null = null, n = 0;
  for (const [s, e] of sentences(text)) {
    const k = wordSpans(text.slice(s, e)).length;
    if (cur && n + k > size) {
      out.push(cur);
      cur = null;
      n = 0;
    }
    cur = cur ? [cur[0], e] : [s, e];
    n += k;
  }
  if (cur) out.push(cur);
  return out;
}

export type Kind = "fixed" | "sentences" | "paragraphs";
export function chunksOf(article: number, kind: Kind, size: number, overlap: number): Span[] {
  const a = ARTICLES[article]!;
  if (kind === "fixed") return fixedChunks(a.text, size, overlap);
  if (kind === "sentences") return sentenceChunks(a.text, size);
  return a.paraStarts.map((st, i) => [st, i + 1 < a.paraStarts.length ? a.paraStarts[i + 1]! - 1 : a.text.length]);
}

export const holds = (article: number, [s, e]: Span, spans: [number, number, number][]) => spans.some(([a, s0, e0]) => a === article && s <= s0 && e0 <= e);

/** Questions for which no chunk holds a whole answer, and the total number of chunks. */
export function cutCount(kind: Kind, size: number, overlap: number): { cut: number; nChunks: number } {
  const per = ARTICLES.map((_, a) => chunksOf(a, kind, size, overlap));
  const cut = CHUNKING.goldSpans.filter((spans) => !spans.some(([a]) => per[a]!.some((c) => holds(a, c, spans)))).length;
  return { cut, nChunks: per.reduce((n, c) => n + c.length, 0) };
}

export const hitAt = (rows: number[][], k: number) => rows.filter((r) => r[0]! > 0 && r[0]! <= k).length / rows.length;
export const within = (rows: number[][], words: number) => rows.filter((r) => r[1 + CHUNKING.budgets.indexOf(words)] === 1).length / rows.length;
export function settingLabel(s: Pick<ChunkSetting, "kind" | "size" | "overlap" | "titled">): string {
  const base = s.kind === "fixed" ? `${s.size} words, ${Math.round(s.overlap * 100)}% overlap` : s.kind === "sentences" ? `sentences, up to ${s.size} words` : s.kind === "paragraphs" ? "SQuAD's paragraphs" : "whole articles";
  return base + (s.titled ? ", title in front" : "");
}
