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
  /** Recorded on the lesson-5 groups (batch, overfit); older groups used batch 32 on the whole training set. */
  batch: number;
  dropout: number;
  train_chars: number;
  epochs: number;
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
    batch: Run[];
    accum: { steps: number; batch: number; micro: number; accum_steps: number; loss_one_batch: number[]; loss_accumulated: number[]; max_loss_diff: number; max_weight_diff: number };
    overfit: Run[];
  };
};
