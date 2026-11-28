/** Typed access to the real IsoFLOP scaling sweep of tiny character-level GPTs (scripts/record-m05-scaling.mjs),
 *  plus published scaling-law numbers, each checked against the paper it cites. */
import raw from "./scaling.json";

export interface ScaleSize {
  layers: number;
  d_model: number;
  heads: number;
  params: number;
  peak_lr: number;
}

export interface ScaleRun {
  budget: number;
  size: number;
  params: number;
  steps: number;
  tokens: number;
  flops: number;
  epochs: number;
  val: number;
  train: number;
  curve: { step: number; val: number }[];
  seconds: number;
}

export const SCALING = raw as unknown as {
  torch: string;
  data: { text: string; train_chars: number; val_chars: number; vocab: number };
  recipe: { context: number; batch: number; tokens_per_step: number; optimizer: string; schedule: string; peak_lr: string; flops: string; steps_range: [number, number] };
  sizes: ScaleSize[];
  runs: ScaleRun[];
};

/** The compute budgets of the sweep, smallest first. */
export const BUDGETS = [...new Set(SCALING.runs.map((r) => r.budget))].sort((a, b) => a - b);

export interface LossFit {
  E: number;
  A: number;
  B: number;
  alpha: number;
  beta: number;
}

/** Two published fits of L(N, D) = E + A/N^α + B/D^β (nats per token on DeepMind's MassiveText). */
export const FITS: Record<"hoffmann" | "replication", { label: string; source: string; fit: LossFit }> = {
  hoffmann: { label: "Hoffmann et al. 2022 (Eq. 10)", source: "Chinchilla paper, Appendix D.2, Eq. 10", fit: { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 } },
  replication: { label: "Besiroglu et al. 2024 re-fit", source: "Chinchilla Scaling: A replication attempt, Eq. 3", fit: { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 } },
};

/** Published training runs: parameters and training tokens. Compute is 6·N·D. */
export const PUBLISHED = [
  { name: "GPT-3 175B", params: 175e9, tokens: 300e9, source: "Chinchilla Table 1" },
  { name: "Gopher 280B", params: 280e9, tokens: 300e9, source: "Chinchilla Table 1" },
  { name: "Chinchilla 70B", params: 70e9, tokens: 1.4e12, source: "Chinchilla Table 1" },
  { name: "Llama 3 8B", params: 8.03e9, tokens: 15e12, source: "Llama 3 model card: over 15T tokens" },
  { name: "Llama 3 405B", params: 405e9, tokens: 15.6e12, source: "Llama 3 paper §1: 15.6T tokens, 3.8 × 10²⁵ FLOPs" },
] as const;

/** The fitted loss at N parameters and D tokens. */
export function fitLoss(f: LossFit, N: number, D: number): number {
  return f.E + f.A / N ** f.alpha + f.B / D ** f.beta;
}

/** Chinchilla Eq. 4: the compute-optimal N and D for C = 6ND under a fitted law. */
export function fitOptimal(f: LossFit, C: number): { N: number; D: number } {
  const G = ((f.alpha * f.A) / (f.beta * f.B)) ** (1 / (f.alpha + f.beta));
  const N = G * (C / 6) ** (f.beta / (f.alpha + f.beta));
  return { N, D: C / (6 * N) };
}

/** Least squares fit of y = c0 + c1·x + c2·x² (normal equations, 3 × 3). */
export function fitParabola(xs: number[], ys: number[]): [number, number, number] {
  const S = (k: number) => xs.reduce((s, x) => s + x ** k, 0);
  const T = (k: number) => xs.reduce((s, x, i) => s + x ** k * ys[i]!, 0);
  const M = [
    [xs.length, S(1), S(2), T(0)],
    [S(1), S(2), S(3), T(1)],
    [S(2), S(3), S(4), T(2)],
  ];
  for (let c = 0; c < 3; c++) {
    for (let r = c + 1; r < 3; r++) {
      const f = M[r]![c]! / M[c]![c]!;
      for (let k = c; k < 4; k++) M[r]![k]! -= f * M[c]![k]!;
    }
  }
  const out = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let v = M[r]![3]!;
    for (let k = r + 1; k < 3; k++) v -= M[r]![k]! * out[k]!;
    out[r] = v / M[r]![r]!;
  }
  return out as [number, number, number];
}

/** For one budget: the parabola in log10(N) through its runs and the N at its minimum. */
export function isoflopMinimum(budget: number): { coef: [number, number, number]; logN: number; N: number; D: number } {
  const rs = SCALING.runs.filter((r) => r.budget === budget);
  const coef = fitParabola(rs.map((r) => Math.log10(r.params)), rs.map((r) => r.val));
  const logN = -coef[1] / (2 * coef[2]);
  const N = 10 ** logN;
  return { coef, logN, N, D: budget / (6 * N) };
}

/** Straight-line fit of log10(N_opt) against log10(C): the exponent a in N_opt ∝ C^a. */
export function frontierFit(): { a: number; b0: number } {
  const xs = BUDGETS.map((c) => Math.log10(c));
  const ys = BUDGETS.map((c) => isoflopMinimum(c).logN);
  const mx = xs.reduce((s, v) => s + v, 0) / xs.length;
  const my = ys.reduce((s, v) => s + v, 0) / ys.length;
  const a = xs.reduce((s, x, i) => s + (x - mx) * (ys[i]! - my), 0) / xs.reduce((s, x) => s + (x - mx) ** 2, 0);
  return { a, b0: my - a * mx };
}
