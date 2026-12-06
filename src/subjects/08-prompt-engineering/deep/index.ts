import type { DeepContent } from "../../../core/types";
import { deepData } from "./data";
import { promptAnatomy } from "./prompt-anatomy";

/** Module 08's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "prompt-anatomy": promptAnatomy },
  data: deepData,
};
