// @vitest-environment node
/**
 * Every deep lesson in Module 06 meets the depth standard, every exercise solution passes its checks while the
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

describe("Module 06 deep lessons are wired", () => {
  it("its steps are deep lessons, in curriculum order", () => {
    expect(steps.map((s) => s.id)).toEqual(["metrics", "task-head", "train-head", "zero-shot", "generative", "confidence", "comparator", "recap"]);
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
  // Counts an unparsable answer (-1) in the last column, through Python's negative indexing.
  ["metrics", "p1", edited("metrics", "p1", "if 0 <= p < n:", "if p < n:")],
  // Rows and columns swapped.
  ["metrics", "p1", edited("metrics", "p1", "cm[t, p] += 1", "cm[p, t] += 1")],
  // Precision and recall swapped.
  ["metrics", "p2", edited("metrics", "p2", "return p, r, f", "return r, p, f")],
  // The macro average weighted by class size.
  ["metrics", "p2", edited("metrics", "p2", "return float(scores.mean()), ", "return float((scores * support).sum() / support.sum()), ")],
  // The plain normal interval: it collapses to a point at 20 of 20.
  ["metrics", "p3", edited("metrics", "p3", "return centre - half, centre + half", "h = z * math.sqrt(p * (1 - p) / n)\n    return p - h, p + h")],
  // Ignores the base rate of the negatives.
  ["metrics", "p3", edited("metrics", "p3", "false_positive_rate * (1 - base_rate)", "false_positive_rate")],
  // Forgets the scale: vectors of length about 60.
  ["task-head", "p1", edited("task-head", "p1", " * v[\"scale\"]", "")],
  // No maximum subtracted: overflow.
  ["task-head", "p2", edited("task-head", "p2", "np.exp(z - z.max(axis=1, keepdims=True))", "np.exp(z)")],
  // No bias weights counted.
  ["task-head", "p2", edited("task-head", "p2", "features * classes + classes", "features * classes")],
  // Centroids left unnormalised.
  ["task-head", "p3", edited("task-head", "p3", "return C / np.linalg.norm(C, axis=1, keepdims=True)", "return C")],
  // Regularises the bias-free gradient's loss but not the gradient.
  ["train-head", "p1", edited("train-head", "p1", "X.T @ d / n + l2 * W", "X.T @ d / n")],
  // Forgets the one-hot: the gradient is p, not p - y.
  ["train-head", "p1", edited("train-head", "p1", "d[np.arange(n), y] -= 1", "pass")],
  // Steps up the gradient.
  ["train-head", "p2", edited("train-head", "p2", "W - lr * gW, b - lr * gb", "W + lr * gW, b + lr * gb")],
  // Chooses on the training set.
  ["train-head", "p3", edited("train-head", "p3", "accuracy(W, b, X_va, y_va)", "accuracy(W, b, X_tr, y_tr)")],
  // Dot product without dividing by the lengths.
  ["zero-shot", "p1", edited("zero-shot", "p1", "return (Xn @ Ln.T)", "return (X @ L.T)")],
  // Takes the first wording instead of the best.
  ["zero-shot", "p2", edited("zero-shot", "p2", "best = max(acc, key=acc.get)", "best = list(acc)[0]")],
  // The blend weights swapped.
  ["zero-shot", "p3", edited("zero-shot", "p3", "(k * np.asarray(label_vectors, dtype=float) + n * np.asarray(centroids, dtype=float))", "(n * np.asarray(label_vectors, dtype=float) + k * np.asarray(centroids, dtype=float))")],
  // Accepts a label that merely appears inside the answer.
  ["generative", "p1", edited("generative", "p1", "return labels.index(a) if a in labels else -1", "return next((i for i, l in enumerate(labels) if l.split('_')[0] in a), -1)")],
  // Drops unparsable answers from the score.
  ["generative", "p1", edited("generative", "p1", "/ len(truth)", "/ max(1, sum(p >= 0 for p in preds))")],
  // Runs .format on a message that may contain braces.
  ["generative", "p2", edited("generative", "p2", "Message: {message}", "Message: {message.format()}")],
  // Does not renormalise over the letters.
  ["generative", "p3", edited("generative", "p3", "return [x / total for x in p]", "return p")],
  // Every repeated first token counts as ambiguous, whatever it led to.
  ["generative", "p3", edited("generative", "p3", "if len(s) > 1", "if len(s) > 0")],
  // Averages the bins without weighting them by size.
  ["confidence", "p1", edited("confidence", "p1", "total += m.mean() *", "total += (1 / bins) *")],
  // A confidence of exactly 1 falls outside the last bin.
  ["confidence", "p1", edited("confidence", "p1", "np.minimum((conf * bins).astype(int), bins - 1)", "(conf * bins).astype(int)")],
  // Multiplies by T instead of dividing.
  ["confidence", "p2", edited("confidence", "p2", "softmax(z / T)", "softmax(z * T)")],
  // The least confident answers first.
  ["confidence", "p3", edited("confidence", "p3", "np.argsort(-np.asarray(conf), kind=\"stable\")", "np.argsort(np.asarray(conf), kind=\"stable\")")],
  // The strictest threshold instead of the lowest.
  ["confidence", "p3", edited("confidence", "p3", "float(min(good))", "float(max(good))")],
  // One-sided: forgets to double.
  ["comparator", "p1", edited("comparator", "p1", "2 * sum(", "sum(")],
  // Resamples the two methods separately.
  ["comparator", "p2", edited("comparator", "p2", "d[rng.integers(0, len(d), len(d))].mean()", "(a == y)[rng.integers(0, len(d), len(d))].mean() - (b == y)[rng.integers(0, len(d), len(d))].mean()")],
  // Escalates the confident messages.
  ["comparator", "p3", edited("comparator", "p3", "np.where(conf >= t, cheap, strong)", "np.where(conf < t, cheap, strong)")],
  // No regularisation at all.
  ["recap", "p1", edited("recap", "p1", " + l2 * W", "")],
  // F1 counts a wrong prediction twice.
  ["recap", "p2", edited("recap", "p2", "2 * tp / (2 * tp + wrong)", "2 * tp / (2 * tp + 2 * wrong)")],
  // Answers nothing even when the target is reachable.
  ["recap", "p3", edited("recap", "p3", "return float(min(good)) if good else 1.01", "return 1.01")],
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
