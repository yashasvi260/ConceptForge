// @vitest-environment node
/**
 * Every deep lesson in Module 05 meets the depth standard, every exercise solution passes its checks while the
 * untouched starter fails them cleanly, and every worked-example table is exactly what its script prints.
 * Runs real Python (Pyodide, same release as the page).
 */
import { loadPyodide, type PyodideInterface } from "pyodide";
import { beforeAll, describe, expect, it } from "vitest";
import { validateDeep } from "../../../core/deep";
import { PYODIDE_CDN } from "../../../py/program";
import { runInPyodide } from "../../../py/runCore";
import { steps } from "../steps";
import { content } from ".";

const deepData = content.data;
const WORKED = import.meta.glob("./worked/*.py", { query: "?raw", import: "default", eager: true }) as Record<string, string>;

let py: PyodideInterface;
beforeAll(async () => {
  py = await loadPyodide({ packageBaseUrl: PYODIDE_CDN });
  await py.loadPackage("numpy", { messageCallback: () => {} });
}, 180_000);

/** Runs a worked-example script with the same DATA map the page uses. */
function runScript(src: string): string {
  let out = "";
  py.setStdout({ batched: (s) => (out += s + "\n") });
  try {
    const globals = py.toPy({});
    globals.set("_data_json", JSON.stringify(deepData));
    py.runPython("import json\nDATA = json.loads(_data_json)", { globals });
    py.runPython(src, { globals });
  } finally {
    py.setStdout();
  }
  return out;
}

/** Steps marked deep, in step order, each with its lesson attached. */
const deepSteps = steps.filter((s) => s.deep).map((s) => ({ ...s, lesson: content.lessons[s.id] }));

describe("Module 05 deep lessons are wired", () => {
  it("its steps are deep lessons, in curriculum order", () => {
    expect(steps.map((s) => s.id)).toEqual(["next-token-loss", "gradients", "gradient-descent", "adam-schedules", "batches-overfitting", "training-memory", "scaling-laws", "recap"]);
    expect(steps.every((s) => s.deep === true)).toBe(true);
  });

  it("every step marked deep has a lesson, and every lesson's step is marked deep", () => {
    expect(deepSteps.map((s) => s.id)).toEqual(steps.filter((s) => content.lessons[s.id]).map((s) => s.id));
    expect(deepSteps.length).toBe(Object.keys(content.lessons).length);
  });

  it("each exercise id is unique", () => {
    const ids = Object.values(content.lessons).map((d) => d.build.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe.each(deepSteps.map((s) => [s.id, s] as const))("deep lesson %s", (_id, step) => {
  it("meets the depth standard", () => {
    expect(validateDeep(step.lesson!)).toEqual([]);
  });

  it("each exercise solution passes and each starter fails its checks without crashing", async () => {
    const ex = step.lesson!.build;
    const data = ex.data ? deepData[ex.data] : null;
    if (ex.data) expect(data, `deepData.${ex.data}`).toBeDefined();
    for (const [i, part] of ex.parts.entries()) {
      const prelude = ex.parts.slice(0, i).map((p) => p.solution).join("\n\n");
      const base = { prelude, checks: part.checks, data, packages: ex.packages };
      const good = await runInPyodide(py, { ...base, learnerCode: part.solution });
      expect(good, `${part.id} solution`).toMatchObject({ status: "pass", error: null });
      const starter = await runInPyodide(py, { ...base, learnerCode: part.starter });
      expect(starter, `${part.id} starter must fail its checks cleanly`).toMatchObject({ status: "fail", error: null });
    }
  }, 60_000);

  it("worked tables equal what their scripts print", () => {
    for (const b of step.lesson!.worked) {
      if (b.kind !== "table") continue;
      const src = WORKED[`./${b.source}`];
      expect(src, `missing ${b.source}`).toBeDefined();
      const printed = JSON.parse(runScript(src!)) as Record<string, unknown>;
      expect(printed[b.caption], `${b.source} → "${b.caption}"`).toEqual(b.rows);
    }
  });

  it("has hints for every part and keeps parts short", () => {
    for (const p of step.lesson!.build.parts) {
      expect(p.hints.length, `${p.id} hints`).toBeGreaterThanOrEqual(1);
      expect(p.solution.split("\n").length, `${p.id} solution length`).toBeLessThanOrEqual(36);
    }
  });
});

/** A part's solution with one edit applied (the edit must match, so a changed solution can't silently void the case). */
function edited(step: string, partId: string, from: string, to: string): string {
  const sol = content.lessons[step]!.build.parts.find((p) => p.id === partId)!.solution;
  if (!sol.includes(from)) throw new Error(`${step} ${partId}: edit target not found: ${from}`);
  return sol.replace(from, to);
}

/** Plausible wrong answers that must NOT pass: checks have to test the concept, not just the shape. */
const WRONG: [step: string, part: string, code: string][] = [
  // Forgets the shift: the targets are the inputs, so each position only copies itself.
  ["next-token-loss", "p1", "import numpy as np\ndef make_examples(ids):\n    return list(ids), list(ids)\ndef batch_inputs_targets(batch):\n    batch = np.asarray(batch)\n    return batch[:, :-1], batch[:, :-1]\ndef predictions_per_step(batch_size, seq_len):\n    return batch_size * seq_len"],
  // Shifts across the batch axis instead of the sequence axis.
  ["next-token-loss", "p1", "import numpy as np\ndef make_examples(ids):\n    return list(ids[:-1]), list(ids[1:])\ndef batch_inputs_targets(batch):\n    batch = np.asarray(batch)\n    return batch[:-1], batch[1:]\ndef predictions_per_step(batch_size, seq_len):\n    return batch_size * (seq_len - 1)"],
  // Sums instead of averaging, and counts the padding.
  ["next-token-loss", "p2", "import numpy as np\ndef cross_entropy(logits, targets, ignore_index=-100):\n    logits = np.asarray(logits, dtype=float); targets = np.asarray(targets)\n    s = logits - logits.max(axis=1, keepdims=True)\n    logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))\n    return float(-logp[np.arange(len(targets)), targets].sum())"],
  // Unstable: no max subtracted, so logits of 1000 overflow.
  ["next-token-loss", "p2", "import numpy as np\ndef cross_entropy(logits, targets, ignore_index=-100):\n    logits = np.asarray(logits, dtype=float); targets = np.asarray(targets)\n    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)\n    keep = targets != ignore_index\n    return float(-np.log(p[np.arange(len(targets))[keep], targets[keep]]).mean())"],
  // Bits per character with the natural log left in nats.
  ["next-token-loss", "p3", "import math\nimport numpy as np\ndef uniform_loss(vocab_size):\n    return math.log(vocab_size)\ndef unigram_loss(target_counts, total, vocab_size):\n    p = (np.asarray(target_counts, dtype=float) + 1) / (total + vocab_size)\n    return float(-np.log(p).mean())\ndef bits_per_char(loss_per_token, n_predictions, n_chars):\n    return loss_per_token * n_predictions / n_chars"],
  // One-sided difference: off by about 3w·h on w³.
  ["gradients", "p1", "import numpy as np\ndef numeric_grad(f, w, h=1e-5):\n    w = np.array(w, dtype=float); g = np.zeros_like(w); base = f(w)\n    for i in np.ndindex(w.shape):\n        old = w[i]; w[i] = old + h; g[i] = (f(w) - base) / h; w[i] = old\n    return g"],
  // Forgets the −1 at the target: every logit is pushed down.
  ["gradients", "p2", "import numpy as np\ndef softmax_ce_grad(z, y):\n    z = np.asarray(z, dtype=float); s = z - z.max(); p = np.exp(s) / np.exp(s).sum()\n    return float(-np.log(p[y])), p"],
  // The sign flipped: y − p.
  ["gradients", "p2", "import numpy as np\ndef softmax_ce_grad(z, y):\n    z = np.asarray(z, dtype=float); s = z - z.max(); p = np.exp(s) / np.exp(s).sum()\n    g = -p.copy(); g[y] += 1\n    return float(-np.log(p[y])), g"],
  // Forgets tanh's local slope.
  ["gradients", "p3", "import numpy as np\ndef two_layer(x, y, W1, b1, W2, b2):\n    h = np.tanh(x @ W1 + b1); z = h @ W2 + b2\n    loss, dz = softmax_ce_grad(z, y)\n    da = W2 @ dz\n    return loss, {'W1': np.outer(x, da), 'b1': da, 'W2': np.outer(h, dz), 'b2': dz}"],
  // Uses W2 without transposing the flow: gradient sent down with the wrong product.
  ["gradients", "p3", "import numpy as np\ndef two_layer(x, y, W1, b1, W2, b2):\n    h = np.tanh(x @ W1 + b1); z = h @ W2 + b2\n    loss, dz = softmax_ce_grad(z, y)\n    da = (W2.sum(axis=1) * dz.sum()) * (1 - h ** 2)\n    return loss, {'W1': np.outer(x, da), 'b1': da, 'W2': np.outer(h, dz), 'b2': dz}"],
  // Steps WITH the gradient instead of against it.
  ["gradient-descent", "p1", "import numpy as np\ndef gd_step(w, grad, lr):\n    return np.asarray(w, dtype=float) + lr * np.asarray(grad, dtype=float)\ndef run_gd(grad_fn, w0, lr, steps):\n    path = [np.asarray(w0, dtype=float)]\n    for _ in range(steps):\n        path.append(gd_step(path[-1], grad_fn(path[-1]), lr))\n    return np.array(path)\ndef max_stable_lr(c):\n    return 2.0 / float(np.max(c))"],
  // Stable limit from the SHALLOWEST direction.
  ["gradient-descent", "p1", "import numpy as np\ndef gd_step(w, grad, lr):\n    return np.asarray(w, dtype=float) - lr * np.asarray(grad, dtype=float)\ndef run_gd(grad_fn, w0, lr, steps):\n    path = [np.asarray(w0, dtype=float)]\n    for _ in range(steps):\n        path.append(gd_step(path[-1], grad_fn(path[-1]), lr))\n    return np.array(path)\ndef max_stable_lr(c):\n    return 2.0 / float(np.min(c))"],
  // Uses the same first batch every step (never moves through the data).
  ["gradient-descent", "p2", "import numpy as np\ndef sgd(X, y, lr, batch_size, epochs, rng):\n    w = np.zeros(X.shape[1]); losses = []\n    for _ in range(epochs):\n        for i in range(0, len(X), batch_size):\n            b = np.arange(batch_size)\n            w = w - lr * 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)\n        losses.append(float(np.mean((X @ w - y) ** 2)))\n    return w, losses"],
  // Clips each array separately instead of by the global norm.
  ["gradient-descent", "p3", "import numpy as np\ndef momentum_step(w, v, grad, lr, beta):\n    v = beta * v + grad\n    return w - lr * v, v\ndef clip_by_global_norm(grads, max_norm):\n    norm = float(np.sqrt(sum(float((g ** 2).sum()) for g in grads)))\n    return [g * min(1.0, max_norm / (np.linalg.norm(g) + 1e-12)) for g in grads], norm"],
  // No bias correction: the first step is 0.1/sqrt(0.001) × lr ≈ 3.16 lr.
  ["adam-schedules", "p1", "import numpy as np\ndef adam_step(w, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):\n    m = b1 * m + (1 - b1) * g\n    v = b2 * v + (1 - b2) * g ** 2\n    return w - lr * m / (np.sqrt(v) + eps), m, v"],
  // AdamW done as L2: the decay goes into the gradient.
  ["adam-schedules", "p2", "import numpy as np\ndef adamw_step(w, g, m, v, t, lr, weight_decay, b1=0.9, b2=0.999, eps=1e-8):\n    return adam_step(w, g + weight_decay * w, m, v, t, lr, b1, b2, eps)\ndef adam_l2_step(w, g, m, v, t, lr, l2, b1=0.9, b2=0.999, eps=1e-8):\n    return adam_step(w, g + l2 * w, m, v, t, lr, b1, b2, eps)"],
  // Cosine all the way to zero instead of to the floor.
  ["adam-schedules", "p3", "import math\ndef lr_schedule(step, peak, warmup, total, final_frac=0.1):\n    if step < warmup:\n        return peak * (step + 1) / warmup\n    t = (step - warmup) / max(1, total - warmup)\n    return peak * 0.5 * (1 + math.cos(math.pi * t))"],
  // Forgets the devices.
  ["batches-overfitting", "p1", "def effective_batch(per_device, accum_steps, devices):\n    return per_device * accum_steps\ndef tokens_per_step(per_device, accum_steps, devices, seq_len):\n    return effective_batch(per_device, accum_steps, devices) * seq_len\ndef epochs(steps, batch, seq_len, dataset_tokens):\n    return steps * batch * seq_len / dataset_tokens"],
  // Adds the micro-batch gradients without dividing by k.
  ["batches-overfitting", "p2", "import numpy as np\ndef grad_mse(X, y, w):\n    return 2 * X.T @ (X @ w - y) / len(X)\ndef accumulated_grad(X, y, w, micro_batches):\n    total = np.zeros_like(w)\n    for Xm, ym in zip(np.array_split(X, micro_batches), np.array_split(y, micro_batches)):\n        total += grad_mse(Xm, ym, w)\n    return total"],
  // Stops at the first increase and keeps the LAST checkpoint.
  ["batches-overfitting", "p3", "def early_stop(val_losses, patience):\n    for i in range(1, len(val_losses)):\n        if val_losses[i] >= val_losses[i - 1]:\n            return i, i\n    return len(val_losses) - 1, len(val_losses) - 1\ndef generalisation_gap(train_loss, val_loss):\n    return val_loss - train_loss"],
  // Mixed precision counted as half of fp32.
  ["training-memory", "p1", "def bytes_per_param(mode):\n    return 16 if mode == 'fp32' else 8\ndef training_gb(n_params, mode):\n    return n_params * bytes_per_param(mode) / 1e9\ndef inference_gb(n_params, bytes_per_weight=2):\n    return n_params * bytes_per_weight / 1e9"],
  // Fits a straight line through the origin: misses the attention matrices.
  ["training-memory", "p2", "import numpy as np\ndef fit_linear_quadratic(T1, m1, T2, m2):\n    return (m1 / T1 + m2 / T2) / 2, 0.0\ndef predict(a, b, T):\n    return a * T + b * T ** 2"],
  // Truncates instead of rounding to nearest.
  ["training-memory", "p3", "import numpy as np\ndef to_bf16(x):\n    x = np.asarray(x, dtype=np.float32)\n    return (x.view(np.uint32) & 0xFFFF0000).astype(np.uint32).view(np.float32)\ndef to_fp16(x):\n    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)"],
  // Counts only the forward pass: 2 FLOPs per parameter per token.
  ["scaling-laws", "p1", edited("scaling-laws", "p1", "return 6.0 * n_params * n_tokens", "return 2.0 * n_params * n_tokens")],
  // Fits the parabola in N rather than log N.
  ["scaling-laws", "p2", edited("scaling-laws", "p2", "c2, c1, _ = np.polyfit(np.log10(params), losses, 2)\n    return float(10 ** (-c1 / (2 * c2)))", "c2, c1, _ = np.polyfit(np.asarray(params, dtype=float), losses, 2)\n    return float(-c1 / (2 * c2))")],
  // Forgets the 6: D = C / N spends six times the budget.
  ["scaling-laws", "p3", edited("scaling-laws", "p3", "Ds = C / (6 * Ns)", "Ds = C / Ns")],
  // Assigns into E with fancy indexing: a character repeated in a window keeps only one contribution.
  ["recap", "p2", edited("recap", "p2", "np.add.at(gE, X, de)", "gE[X] += de")],
  // Forgets that the loss is a mean: gradients 64 times too large.
  ["recap", "p2", edited("recap", "p2", "    dz /= B ", "    dz /= 1 ")],
  // Plain Adam: the weight decay is never applied.
  ["recap", "p3", edited("recap", "p3", "step + wd * P[k] if k in (\"W1\", \"W2\") else step", "step")],
];

describe("wrong answers fail", () => {
  it.each(WRONG.filter(([s]) => content.lessons[s]))("%s %s", async (stepId, partId, code) => {
    const ex = content.lessons[stepId]!.build;
    const i = ex.parts.findIndex((p) => p.id === partId);
    const r = await runInPyodide(py, {
      learnerCode: code,
      prelude: ex.parts.slice(0, i).map((p) => p.solution).join("\n\n"),
      checks: ex.parts[i]!.checks,
      data: ex.data ? deepData[ex.data] : null,
      packages: ex.packages,
    });
    expect(r.status).toBe("fail");
  });
});

const LOCAL_SRC = import.meta.glob("./local/*.py", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const CAPTURED = import.meta.glob("./local-outputs.json", { import: "default", eager: true }) as Record<string, Record<string, { code: string; output: string; packages: Record<string, string> }>>;

describe("run-it-locally listings", () => {
  const captured = CAPTURED["./local-outputs.json"] ?? {};
  const listings = Object.values(content.lessons).flatMap((d) => d.local);
  it("every listing has a captured run", () => {
    for (const l of listings) expect(captured[l.id], l.id).toBeDefined();
  });
  it.each(listings.map((l) => [l.id, l] as const))("%s shows code that was actually run, with its real output", (_k, l) => {
    const cap = captured[l.id];
    expect(cap, `no captured run for ${l.id}: run scripts/capture-local-outputs.mjs`).toBeDefined();
    expect(LOCAL_SRC[`./local/${l.id}.py`]).toBe(cap!.code);
    expect(l.code).toBe(cap!.code);
    expect(l.output).toBe(cap!.output);
    const named = l.install.replace(/^pip install /, "").split(" ").map((t) => t.split("==") as [string, string]);
    for (const [pkg, v] of named) expect(v, `${pkg} pin`).toBe(cap!.packages[pkg]);
  });
});
