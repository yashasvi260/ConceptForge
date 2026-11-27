import type { DeepContent } from "../../../core/types";
import { deepData } from "./data";
import { gradients } from "./gradients";
import { nextTokenLoss } from "./next-token-loss";

/** Module 05's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "next-token-loss": nextTokenLoss, gradients },
  data: deepData,
};
