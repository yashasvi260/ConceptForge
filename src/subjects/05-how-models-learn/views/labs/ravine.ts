/** A toy loss surface for the descent labs: L = ½(c₁w₁² + c₂w₂²), a ravine 20× steeper across than along.
 *  Everything here is computed exactly; it is a labelled toy, not a measurement. */
export const CURV = [1, 20] as const;
export const START = [4, 1] as const;

export const ravineLoss = (w: readonly number[]) => 0.5 * (CURV[0] * w[0]! ** 2 + CURV[1] * w[1]! ** 2);

/** Gradient descent with PyTorch-style momentum (v ← βv + g; w ← w − ηv) from START. Returns every point, START first. */
export function descend(lr: number, beta: number, steps: number): number[][] {
  let w: number[] = [...START];
  let v: number[] = [0, 0];
  const path = [w];
  for (let k = 0; k < steps; k++) {
    const g = [CURV[0] * w[0]!, CURV[1] * w[1]!];
    v = [beta * v[0]! + g[0]!, beta * v[1]! + g[1]!];
    w = [w[0]! - lr * v[0]!, w[1]! - lr * v[1]!];
    path.push(w);
  }
  return path;
}

/** Plain gradient descent on this surface is stable only below 2 / (largest curvature) = 0.1. */
export const STABLE_LR = 2 / Math.max(...CURV);

/** Steps until the loss falls below `tol`, or null if it never does within `max`. */
export function stepsToConverge(lr: number, beta: number, tol = 1e-6, max = 2000): number | null {
  const path = descend(lr, beta, max);
  const k = path.findIndex((w) => ravineLoss(w) < tol);
  return k < 0 ? null : k;
}
