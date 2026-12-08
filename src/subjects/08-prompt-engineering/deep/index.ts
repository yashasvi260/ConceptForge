import type { DeepContent } from "../../../core/types";
import { deepData } from "./data";
import { fewShot } from "./few-shot";
import { instructions } from "./instructions";
import { promptAnatomy } from "./prompt-anatomy";
import { roles } from "./roles";

/** Module 08's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "prompt-anatomy": promptAnatomy, instructions, roles, "few-shot": fewShot },
  data: deepData,
};
