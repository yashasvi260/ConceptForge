/** Typed access to the real GPT-2 small training-memory measurements (scripts/record-m05-memory.mjs). */
import raw from "./memory.json";

export interface ActivationRow {
  tokens: number;
  eager_mb: number;
  checkpointing_mb: number;
  bf16_autocast_mb: number;
  bf16_weight_copies_mb: number;
  sdpa_mb: number;
}

export const MEMORY = raw as unknown as {
  model: string;
  transformers: string;
  torch: string;
  config: { layers: number; d_model: number; heads: number; vocab: number };
  static: { params: number; weights_mb: number; grads_mb: number; adam_mb: number; adam_tensors: number; dtype: string };
  activations: ActivationRow[];
  timing: { tokens: number; plain_ms: number; checkpointing_ms: number; cpu_threads: number };
};
