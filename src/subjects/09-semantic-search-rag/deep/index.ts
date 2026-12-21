import type { DeepContent } from "../../../core/types";
import { deepData } from "./data";
import { bm25 } from "./bm25";
import { chunking } from "./chunking";
import { dense } from "./dense";
import { hybrid } from "./hybrid";
import { searchTask } from "./search-task";
import { vectorIndex } from "./vector-index";

/** Module 09's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "search-task": searchTask, bm25, dense, chunking, "vector-index": vectorIndex, hybrid },
  data: deepData,
};
