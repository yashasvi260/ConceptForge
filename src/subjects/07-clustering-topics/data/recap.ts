/** Lesson 9's arithmetic in TypeScript, the same as the Python exercises (deep/py/recap): topic embeddings as the mean
 *  of their documents, outlier reassignment and new-document assignment by cosine similarity, majority match, and
 *  comparing settings by their per-seed scores. */
import { M07, Y } from "./lesson";

let all: Float64Array[] | undefined;
/** All stored MiniLM vectors as decoded from int8 (not re-normalised): the 540 queries, then the 180 held back. */
export function storedVectors(): Float64Array[] {
  if (all) return all;
  const v = M07.vectors;
  const q = new Int8Array(Uint8Array.from(atob(v.int8_b64), (c) => c.charCodeAt(0)).buffer);
  all = Array.from({ length: q.length / v.dim }, (_, i) => Float64Array.from(q.subarray(i * v.dim, (i + 1) * v.dim), (x) => x * v.scale));
  return all;
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!; return s; };
const cos = (a: ArrayLike<number>, b: ArrayLike<number>) => dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));

/** Each topic's mean embedding (noise left out), by sorted topic id. */
export function topicVectors(topics: number[]): { classes: number[]; T: Float64Array[] } {
  const V = storedVectors();
  const classes = [...new Set(topics)].filter((t) => t !== -1).sort((a, b) => a - b);
  const T = classes.map((c) => {
    const m = new Float64Array(V[0]!.length);
    let n = 0;
    topics.forEach((t, i) => { if (t === c) { n++; for (let j = 0; j < m.length; j++) m[j]! += V[i]![j]!; } });
    return m.map((x) => x / n);
  });
  return { classes, T };
}

/** The best topic for a vector by cosine similarity, and that similarity. */
export function nearestTopic(v: ArrayLike<number>, topics: number[]): { topic: number; sim: number } {
  const { classes, T } = topicVectors(topics);
  const sims = T.map((t) => cos(v, t));
  const j = sims.indexOf(Math.max(...sims));
  return { topic: classes[j]!, sim: sims[j]! };
}

/** reduce_outliers(strategy="embeddings") with threshold 0. */
export function reassignOutliers(topics: number[]): number[] {
  const V = storedVectors();
  return topics.map((t, i) => (t === -1 ? nearestTopic(V[i]!, topics).topic : t));
}

/** Majority intent of each topic in the training documents. */
export function majorities(topics: number[]): Map<number, number> {
  const out = new Map<number, number>();
  for (const c of new Set(topics)) {
    if (c === -1) continue;
    const counts = new Map<number, number>();
    topics.forEach((t, i) => { if (t === c) counts.set(Y[i]!, (counts.get(Y[i]!) ?? 0) + 1); });
    out.set(c, [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]![0]);
  }
  return out;
}

/** The held-back queries assigned by cosine to the default run's topic vectors (no UMAP, no HDBSCAN). */
export function freshByCentroid(): number[] {
  const V = storedVectors();
  return M07.fresh.y.map((_, k) => nearestTopic(V[Y.length + k]!, M07.topics.assign).topic);
}

export function majorityMatch(assigned: number[]): number {
  const maj = majorities(M07.topics.assign);
  return assigned.filter((t, k) => maj.get(t) === M07.fresh.y[k]).length / assigned.length;
}

export const spread = (v: number[]) => {
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  return { mean, sd: Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length), min: Math.min(...v), max: Math.max(...v) };
};
export function verdict(a: number[], b: number[]): "better" | "worse" | "overlap" {
  if (Math.min(...a) > Math.max(...b)) return "better";
  if (Math.max(...a) < Math.min(...b)) return "worse";
  return "overlap";
}
