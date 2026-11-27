import train from "../data/training.json";

/** Data injected into Python as DATA, keyed by Exercise.data. Every number is recorded or computed, never typed. */
export const deepData: Record<string, unknown> = {
  /** Real GPT-2 small training-objective data (scripts/record-m05-training.mjs). */
  m05: { train },
};
