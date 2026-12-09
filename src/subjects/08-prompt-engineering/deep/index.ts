import type { DeepContent } from "../../../core/types";
import { cot } from "./cot";
import { deepData } from "./data";
import { fewShot } from "./few-shot";
import { instructions } from "./instructions";
import { promptAnatomy } from "./prompt-anatomy";
import { roles } from "./roles";
import { selfConsistency } from "./self-consistency";
import { structured } from "./structured";

/** Module 08's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "prompt-anatomy": promptAnatomy, instructions, roles, "few-shot": fewShot, structured, cot, "self-consistency": selfConsistency },
  data: deepData,
};
