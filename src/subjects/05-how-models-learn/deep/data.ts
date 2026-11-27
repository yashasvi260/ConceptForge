import { MODEL_CONFIGS, paramBreakdown } from "../../01-intro-llms/modelConfigs";
import memory from "../data/memory.json";
import runs from "../data/runs.json";
import train from "../data/training.json";

/** Data injected into Python as DATA, keyed by Exercise.data. Every number is recorded or computed, never typed. */
export const deepData: Record<string, unknown> = {
  /** Real GPT-2 small training-objective data (scripts/record-m05-training.mjs) and real tiny-GPT training runs
   *  (scripts/record-m05-runs.mjs). */
  m05: { train, runs, memory, models: MODEL_CONFIGS.map((c) => ({ name: c.name, params: paramBreakdown(c).total })) },
};
