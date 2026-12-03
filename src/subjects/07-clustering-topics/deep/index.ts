import type { DeepContent } from "../../../core/types";
import { clusterGoal } from "./cluster-goal";
import { deepData } from "./data";

/** Module 07's deep lessons by step id, loaded on demand (see index.ts loadDeep). */
export const content: DeepContent = {
  lessons: { "cluster-goal": clusterGoal },
  data: deepData,
};
