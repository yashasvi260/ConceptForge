import type { DeepContent } from "../../../core/types";
import { comparator } from "./comparator";
import { confidence } from "./confidence";
import { generative } from "./generative";
import { metrics } from "./metrics";
import { recap } from "./recap";
import { taskHead } from "./task-head";
import { trainHead } from "./train-head";
import { zeroShot } from "./zero-shot";
import { deepData } from "./data";

/** Module 06's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { metrics, "task-head": taskHead, "train-head": trainHead, "zero-shot": zeroShot, generative, confidence, comparator, recap },
  data: deepData,
};
