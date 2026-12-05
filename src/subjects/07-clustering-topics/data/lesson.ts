/** Typed access to Module 07's recorded results (scripts/make-m07-lesson-data.mjs) and the arithmetic the labs share. */
import raw from "./lesson.json";

export interface Score { clusters: number; noise: number; ari: number; ami: number; ari_clustered: number | null; purity: number }
export interface Spread { mean: number; sd: number; min: number; max: number }
export interface KmeansRow extends Score { k: number; inertia: number; silhouette: number }

export interface Geometry { keep10: number; agree10: number; core_ratio: number }
export interface PcaRow extends Geometry { dims: number; variance: number; hdbscan10: Score; kmeans18: Score }

export interface Embedder { model: string; dim: number; knn10: number; kmeans18: Record<"ari" | "ami" | "purity", Spread> }

export const M07 = raw as unknown as {
  source: string;
  vectors: { model: string; dim: number; scale: number; int8_b64: string };
  embedders: Record<"tfidf" | "minilm" | "mpnet" | "bge_small", Embedder>;
  labels: { id: string; source: string; theme: string }[];
  texts: string[];
  y: number[];
  baselines: {
    random18: Record<"ari" | "ami" | "purity", Spread>;
    one_cluster: Score;
    singletons: Score;
    themes_as_clusters: Score;
    truth: Score;
    silhouette_truth: number;
    kmeans_by_k: Record<string, Score>;
  };
  kmeans_sweep: KmeansRow[];
  kmeans18: { assign: number[]; dist: number[]; fresh_assign: number[]; score: Score };
  fresh: { texts: string[]; y: number[]; majority_match: number; assigned: number[]; outlier_share: number; majority_match_assigned: number };
  umap5: number[][];
  concentration: { minilm_384: number };
  before_clustering: Record<string, Record<"hdbscan10" | "kmeans18", Score>>;
  layout2d: [number, number][];
  hdbscan_sweep: { min_cluster_size: number; eom: Score; leaf: Score; seeds_eom: Record<"ari" | "noise" | "clusters", Spread> }[];
  hdbscan_ref: { labels: number[]; glosh: number[]; tree_default: number; tree_exact: number; persistence: number[] };
  min_samples: Record<string, Score>;
  dbscan: (Score & { eps: number })[];
  umap_grid: (Score & { n_neighbors: number; min_dist: number; n_components: number; trust10: number })[];
  umap_seed_spread: ({ n_neighbors: number; min_dist: number; n_components: number } & Record<"ari" | "noise" | "clusters" | "trust10", Spread>)[];
  umap_ab: Record<string, [number, number]>;
  umap_graph: { sigma: number[]; rho: number[]; sum: number; trust_umap5: number; trust_layout2d: number };
  reduce: {
    uniform: Record<string, { contrast: number; core_ratio: number }>;
    explained: number[];
    pca_sweep: PcaRow[];
    spaces: Record<string, Geometry>;
  };
  topics: {
    assign: number[];
    score: Score;
    majority: Record<string, { intent: string; share: number; size: number }>;
    representations: Record<"raw" | "stopwords" | "keybert" | "mmr", { words: Record<string, string[]>; npmi: number; diversity: number }>;
    ctfidf_top: Record<string, [string, number][]>;
    representative_docs: Record<string, string[]>;
  };
  stop_words: string[];
  mmr_inputs: Record<string, { words: string[]; topic_sim: number[]; word_sim: number[][] }>;
  names: {
    model: string;
    ollama: string;
    byTopic: Record<string, Record<NameVariant, string>>;
    templates: { intro: string; keywords: string; docs: string; ask: string; variants: Record<NameVariant, ("intro" | "keywords" | "docs" | "ask")[]> };
    prompts: Record<string, string>;
  };
  pipeline_swaps: Record<SwapName, { rows: SwapRow[]; summary: Record<"ari" | "ami" | "purity" | "noise" | "clusters" | "npmi" | "fresh_match" | "fresh_noise", Spread> }>;
  outliers: Record<"default" | "leaf5", { before: Score; after: Record<OutlierStrategy, Score & { labels?: number[] }> }>;
  seeds: (Score & { seed: number; npmi: number; diversity: number })[];
  flan_names: { model: string; prompt: string; names: Record<string, string> };
  name_sims: {
    topics: number[];
    intents: string[];
    labels: string[];
    texts: Record<NameSource, string[]>;
    judges: Record<"minilm" | "bge_small", { model: string; sims: Record<NameSource, number[][]> }>;
  };
};
export type SwapRow = Score & { seed: number; npmi: number; diversity: number; fresh_match: number; fresh_noise: number };
export type SwapName = "default" | "bge_small" | "mpnet" | "kmeans18" | "pca5" | "no_reduction";
export type OutlierStrategy = "c-tf-idf" | "embeddings" | "distributions";
export type NameVariant = "keywords" | "docs" | "both";
export type NameSource = "gemma_keywords" | "gemma_docs" | "gemma_both" | "flan" | "ctfidf5" | "keybert5";

export const IDS = M07.labels.map((l) => l.id);
export const Y = M07.y;

/** Clusters × labels counts; noise (−1) is left out. Rows follow the sorted cluster ids. */
export function contingency(assign: number[], truth: number[] = Y): { ids: number[]; table: number[][] } {
  const ids = [...new Set(assign)].filter((c) => c !== -1).sort((a, b) => a - b);
  const table = ids.map(() => new Array<number>(IDS.length).fill(0));
  assign.forEach((c, i) => { if (c !== -1) table[ids.indexOf(c)]![truth[i]!]! += 1; });
  return { ids, table };
}

const pairs = (n: number) => (n * (n - 1)) / 2;

/** Adjusted Rand index, with noise treated as one more cluster (as scikit-learn does). */
export function ari(assign: number[], truth: number[] = Y): number {
  const cs = [...new Set(assign)];
  const t = cs.map(() => new Array<number>(Math.max(...truth) + 1).fill(0));
  assign.forEach((c, i) => { t[cs.indexOf(c)]![truth[i]!]! += 1; });
  const index = t.flat().reduce((s, n) => s + pairs(n), 0);
  const a = t.reduce((s, r) => s + pairs(r.reduce((x, y) => x + y, 0)), 0);
  const b = t[0]!.map((_, j) => t.reduce((s, r) => s + r[j]!, 0)).reduce((s, n) => s + pairs(n), 0);
  const expected = (a * b) / pairs(truth.length);
  return (index - expected) / ((a + b) / 2 - expected);
}

/** k-means runs with a recorded score, sorted by k (the sweep plus k = 54 and 180). */
export const KMEANS: (Score & { k: number })[] = [
  ...M07.kmeans_sweep,
  ...["54", "180"].map((k) => ({ k: Number(k), ...M07.baselines.kmeans_by_k[k]! })),
].sort((a, b) => a.k - b.k);
