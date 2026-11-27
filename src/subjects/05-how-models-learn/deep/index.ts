import type { DeepContent } from "../../../core/types";
import { adamSchedules } from "./adam-schedules";
import { deepData } from "./data";
import { gradientDescent } from "./gradient-descent";
import { gradients } from "./gradients";
import { nextTokenLoss } from "./next-token-loss";

/** Module 05's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "next-token-loss": nextTokenLoss, gradients, "gradient-descent": gradientDescent, "adam-schedules": adamSchedules },
  data: deepData,
};
