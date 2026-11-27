/** Typed access to the real tiny-GPT training runs (scripts/record-m05-runs.mjs). */
import raw from "./runs.json";

export interface LogRow { step: number; loss: number | null; grad_norm: number | null; lr: number }
export interface EvalRow { step: number; train: number; val: number }
export interface Run {
  name: string;
  opt: "sgd" | "adam" | "adamw";
  lr: number;
  momentum: number;
  weight_decay: number;
  l2: number;
  warmup: number;
  cosine: boolean;
  clip: number | null;
  steps: number;
  first: { step: number; loss: number | null; grad_norm: number | null }[];
  log: LogRow[];
  eval: EvalRow[];
  weight_norm: { step: number; norm: number }[];
  diverged_at: number | null;
  seconds: number;
  final_val: number | null;
}
export interface NoiseRow { batch: number; cosine: number; rel_error: number }

export const RUNS = raw as unknown as {
  torch: string;
  book: string;
  chars: number;
  vocab: number;
  train_chars: number;
  val_chars: number;
  model: { layers: number; d_model: number; heads: number; context: number; params: number };
  batch: number;
  steps: number;
  eval_every: number;
  eval_batches: number;
  log_every: number;
  uniform_loss: number;
  groups: {
    sgd_lr: Run[];
    momentum: Run[];
    clip: Run[];
    noise: { when: string; rows: NoiseRow[] }[];
    optim: Run[];
    streams: Record<string, number[]>;
    decay: Run[];
    schedule: Run[];
    samples: Record<string, string>;
  };
};
