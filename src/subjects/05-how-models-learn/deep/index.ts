import type { DeepContent } from "../../../core/types";
import { adamSchedules } from "./adam-schedules";
import { batchesOverfitting } from "./batches-overfitting";
import { deepData } from "./data";
import { gradientDescent } from "./gradient-descent";
import { gradients } from "./gradients";
import { nextTokenLoss } from "./next-token-loss";
import { trainingMemory } from "./training-memory";

/** Module 05's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "next-token-loss": nextTokenLoss, gradients, "gradient-descent": gradientDescent, "adam-schedules": adamSchedules, "batches-overfitting": batchesOverfitting, "training-memory": trainingMemory },
  data: deepData,
};
