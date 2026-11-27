/** Typed access to the real GPT-2 small training-objective recording (scripts/record-m05-training.mjs). */
import raw from "./training.json";

export interface ObjectiveRow {
  input: string;
  target: string;
  target_id: number;
  p_target: number;
  loss: number;
  guess: string;
  p_guess: number;
  rank: number;
}

export const TRAIN = raw as unknown as {
  model: string;
  transformers: string;
  torch: string;
  config: { vocab: number; d_model: number; layers: number; n_positions: number };
  book: string;
  objective: { text: string; tokens: string[]; ids: number[]; rows: ObjectiveRow[]; hf_loss: number; manual_loss: number; chars: number };
  baselines: {
    tokens: number; chars: number; predictions: number;
    uniform: number; untrained: number; unigram: number; shuffled: number; trained: number;
    unigram_total: number; unigram_distinct: number; first_tokens: string[];
  };
  unigram: { total: number; vocab: number; target_counts: number[] };
  grad_at_logits: {
    position: number; context: string; target: string; vocab: number;
    rows: { token: string; p: number; y: number; autograd: number; p_minus_y: number }[];
    max_abs_diff: number; grad_sum: number;
  };
  backward: {
    tokens: number; cpu_threads: number; params: number; params_with_grad: number; tensors: number;
    forward_ms: number; backward_ms: number; loss: number; global_grad_norm: number;
    largest_grad_norms: { name: string; norm: number }[];
  };
};

export const show = (t: string) => JSON.stringify(t);
export const fmt = (n: number) => n.toLocaleString("en-US");
