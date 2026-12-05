import type { DeepContent } from "../../../core/types";
import { clusterGoal } from "./cluster-goal";
import { deepData } from "./data";
import { embedDocs } from "./embed-docs";
import { kmeans } from "./kmeans";
import { reduce } from "./reduce";
import { umap } from "./umap";
import { hdbscan } from "./hdbscan";
import { topicWords } from "./topic-words";
import { llmNames } from "./llm-names";
import { recap } from "./recap";

/** Module 07's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "cluster-goal": clusterGoal, "embed-docs": embedDocs, kmeans, reduce, umap, hdbscan, "topic-words": topicWords, "llm-names": llmNames, recap },
  data: deepData,
};
