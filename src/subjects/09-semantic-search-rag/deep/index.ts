import type { DeepContent } from "../../../core/types";
import { deepData } from "./data";
import { searchTask } from "./search-task";

/** Module 09's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "search-task": searchTask },
  data: deepData,
};
