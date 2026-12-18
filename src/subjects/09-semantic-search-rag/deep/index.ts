import type { DeepContent } from "../../../core/types";
import { deepData } from "./data";
import { bm25 } from "./bm25";
import { chunking } from "./chunking";
import { dense } from "./dense";
import { searchTask } from "./search-task";

/** Module 09's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "search-task": searchTask, bm25, dense, chunking },
  data: deepData,
};
