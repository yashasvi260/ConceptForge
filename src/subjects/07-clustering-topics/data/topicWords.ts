/** Lesson 7's topic words in TypeScript, the same arithmetic as the Python exercises (deep/py/topic-words):
 *  c-TF-IDF over the recorded default run's topics (noise −1 is a class too), and MMR on the recorded similarities. */
import { M07 } from "./lesson";

const STOP = new Set(M07.stop_words);
export const wordTokens = (s: string, stop: boolean): string[] => (s.toLowerCase().match(/\b\w\w+\b/gu) ?? []).filter((t) => !stop || !STOP.has(t));

export interface Ctfidf { classes: number[]; vocab: string[]; C: number[][]; A: number; idf: number[] }
const cache = new Map<boolean, Ctfidf>();
/** Class × word counts and the idf part of c-TF-IDF: log(1 + A / f), A = int(mean words per class). */
export function ctfidfFor(stop: boolean): Ctfidf {
  const hit = cache.get(stop);
  if (hit) return hit;
  const assign = M07.topics.assign;
  const classes = [...new Set(assign)].sort((a, b) => a - b);
  const vocab = [...new Set(M07.texts.flatMap((d) => wordTokens(d, stop)))].sort();
  const col = new Map(vocab.map((w, j) => [w, j]));
  const C = classes.map(() => new Array<number>(vocab.length).fill(0));
  M07.texts.forEach((d, i) => { for (const w of wordTokens(d, stop)) C[classes.indexOf(assign[i]!)]![col.get(w)!]! += 1; });
  const A = Math.floor(C.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0) / classes.length);
  const idf = vocab.map((_, j) => Math.log(1 + A / C.reduce((s, r) => s + r[j]!, 0)));
  const out = { classes, vocab, C, A, idf };
  cache.set(stop, out);
  return out;
}

export interface WordRow { word: string; count: number; total: number; tf: number; idf: number; weight: number }
/** A topic's words by c-TF-IDF weight. */
export function topicWords(topic: number, stop: boolean, n = 10): WordRow[] {
  const { classes, vocab, C, idf } = ctfidfFor(stop);
  const row = C[classes.indexOf(topic)]!;
  const size = row.reduce((a, b) => a + b, 0);
  return vocab
    .map((word, j) => ({ word, count: row[j]!, total: C.reduce((s, r) => s + r[j]!, 0), tf: row[j]! / size, idf: idf[j]!, weight: (row[j]! / size) * idf[j]! }))
    .filter((r) => r.count > 0)
    .sort((a, b) => b.weight - a.weight || (a.word < b.word ? -1 : 1))
    .slice(0, n);
}

export interface Pick { word: string; topicSim: number; maxSim: number; score: number }
/** MMR over a topic's recorded candidates: (1 − diversity) · sim(word, topic) − diversity · max sim(word, picked). */
export function mmrPicks(topic: number, diversity: number, topN = 10): Pick[] {
  const { words, topic_sim, word_sim } = M07.mmr_inputs[String(topic)]!;
  const first = topic_sim.indexOf(Math.max(...topic_sim));
  const picks: Pick[] = [{ word: words[first]!, topicSim: topic_sim[first]!, maxSim: 0, score: topic_sim[first]! }];
  const picked = [first];
  const rest = words.map((_, i) => i).filter((i) => i !== first);
  for (let s = 1; s < topN; s++) {
    let best = -1, bestScore = -Infinity, bestMax = 0;
    for (const i of rest) {
      const m = Math.max(...picked.map((p) => word_sim[i]![p]!));
      const sc = (1 - diversity) * topic_sim[i]! - diversity * m;
      if (sc > bestScore) [best, bestScore, bestMax] = [i, sc, m];
    }
    picks.push({ word: words[best]!, topicSim: topic_sim[best]!, maxSim: bestMax, score: bestScore });
    picked.push(best);
    rest.splice(rest.indexOf(best), 1);
  }
  return picks;
}

/** Each document of a topic with its cosine similarity to the topic, both weighted by c-TF-IDF's idf (how BERTopic
 *  picks representative documents), most similar first. */
export function docSimilarities(topic: number): { i: number; text: string; sim: number }[] {
  const { classes, vocab, C, idf } = ctfidfFor(true);
  const col = new Map(vocab.map((w, j) => [w, j]));
  const w = C[classes.indexOf(topic)]!.map((c, j) => c * idf[j]!);
  const wn = Math.hypot(...w);
  return M07.topics.assign
    .map((t, i) => ({ t, i }))
    .filter((d) => d.t === topic)
    .map(({ i }) => {
      const v = new Array<number>(vocab.length).fill(0);
      for (const tok of wordTokens(M07.texts[i]!, true)) v[col.get(tok)!]! += idf[col.get(tok)!]!;
      const n = Math.hypot(...v);
      return { i, text: M07.texts[i]!, sim: n > 0 ? v.reduce((s, x, j) => s + x * w[j]!, 0) / (n * wn) : 0 };
    })
    .sort((a, b) => b.sim - a.sim || a.i - b.i);
}

/** S[t][u] = similarity of topic t's description to intent u: where each topic's own intent ranks (1 = closest),
 *  and which intent is closest. */
export function nameRanks(S: number[][]): { rank: number; closest: number }[] {
  return S.map((row, t) => ({ rank: row.filter((x) => x > row[t]!).length + 1, closest: row.indexOf(Math.max(...row)) }));
}
