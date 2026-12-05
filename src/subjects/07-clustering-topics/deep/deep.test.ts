// @vitest-environment node
/**
 * Every deep lesson in Module 07 meets the depth standard, every exercise solution passes its checks while the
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

describe("Module 07 deep lessons are wired", () => {
  it("its steps follow the plan in docs/research/module07-coverage.md", () => {
    expect(steps.map((s) => s.id)).toEqual(["cluster-goal", "embed-docs", "kmeans", "reduce", "umap", "hdbscan", "topic-words", "llm-names", "recap"]);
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
  // Purity over clustered points only: the noise no longer counts as wrong.
  ["cluster-goal", "p1", edited("cluster-goal", "p1", "/ len(truth)", "/ (np.asarray(clusters) != -1).sum()")],
  // Purity from the column maxima (inverse purity) instead of the row maxima.
  ["cluster-goal", "p1", edited("cluster-goal", "p1", ".max(axis=1).sum()", ".max(axis=0).sum()")],
  // The plain Rand-style index, not adjusted for chance.
  ["cluster-goal", "p2", edited("cluster-goal", "p2", "return float((index - expected) / (best - expected))", "return float(index / best)")],
  // Expected index without dividing by all pairs.
  ["cluster-goal", "p2", edited("cluster-goal", "p2", "expected = a * b / pairs(len(t))", "expected = a * b")],
  // a includes the point itself (distance 0), so it is too small.
  ["cluster-goal", "p3", edited("cluster-goal", "p3", "a = D[i, same].sum() / (same.sum() - 1)", "a = D[i, same].mean()")],
  // b from the nearest single point instead of the nearest cluster's mean.
  ["cluster-goal", "p3", edited("cluster-goal", "p3", "b = min(D[i, labels == c].mean()", "b = min(D[i, labels == c].min()")],
  // Dot product of raw vectors instead of cosine: longer vectors win.
  ["embed-docs", "p1", edited("embed-docs", "p1", "U = normalize(X)", "U = np.asarray(X, dtype=float)")],
  // Each query counted as its own nearest neighbour.
  ["embed-docs", "p1", edited("embed-docs", "p1", "    np.fill_diagonal(S, -np.inf)          # a query is not its own neighbour\n", "")],
  // Most dissimilar first.
  ["embed-docs", "p1", edited("embed-docs", "p1", "np.argsort(-S, axis=1", "np.argsort(S, axis=1")],
  // Per-intent agreement divided by all queries instead of the intent's own.
  ["embed-docs", "p2", edited("embed-docs", "p2", "per[y == c].mean()", "per[y == c].sum() / len(y)")],
  // The most common neighbour label without leaving the intent itself out.
  ["embed-docs", "p2", edited("embed-docs", "p2", "found[found != label]", "found")],
  // Raw counts instead of sublinear tf.
  ["embed-docs", "p3", edited("embed-docs", "p3", "tf = np.where(counts > 0, 1 + np.log(np.maximum(counts, 1)), 0)", "tf = counts")],
  // Unsmoothed idf.
  ["embed-docs", "p3", edited("embed-docs", "p3", "idf = np.log((1 + len(docs)) / (1 + df)) + 1", "idf = np.log(len(docs) / df) + 1")],
  // Document frequency from total occurrences, not from how many queries contain the word.
  ["embed-docs", "p3", edited("embed-docs", "p3", "df = (counts > 0).sum(axis=0)", "df = counts.sum(axis=0)")],
  // Inertia from plain distances instead of squared ones.
  ["kmeans", "p1", edited("kmeans", "p1", "inertia = sq_dist(X, C)[np.arange(len(X)), labels].sum()", "inertia = np.sqrt(sq_dist(X, C)[np.arange(len(X)), labels]).sum()")],
  // One assign-and-average step, no loop to convergence.
  ["kmeans", "p1", edited("kmeans", "p1", "        if (new == labels).all():\n            break\n", "        labels = new\n        break\n")],
  // D instead of D².
  ["kmeans", "p2", edited("kmeans", "p2", "d = sq_dist(np.asarray(X, dtype=float), np.asarray(C, dtype=float)).min(axis=1)", "d = np.sqrt(sq_dist(np.asarray(X, dtype=float), np.asarray(C, dtype=float))).min(axis=1)")],
  // Distance to the FARTHEST chosen centre.
  ["kmeans", "p2", edited("kmeans", "p2", ".min(axis=1)", ".max(axis=1)")],
  // Keeps the candidate that lowers the total least.
  ["kmeans", "p3", edited("kmeans", "p3", "best = int(np.argmin(", "best = int(np.argmax(")],
  // Never updates the distances, so every draw uses the first centre's D².
  ["kmeans", "p3", edited("kmeans", "p3", "        d = options[best]\n", "")],
  // Contrast against the mean distance instead of the nearest.
  ["reduce", "p1", edited("reduce", "p1", "out.append((d.max() - d.min()) / d.min())", "out.append((d.max() - d.min()) / d.mean())")],
  // Counts the point itself as its own nearest neighbour.
  ["reduce", "p1", edited("reduce", "p1", "core = np.sort(D, axis=1)[:, k]", "core = np.sort(D, axis=1)[:, k - 1]")],
  // Forgets to centre.
  ["reduce", "p2", edited("reduce", "p2", "Xc = X - X.mean(axis=0)", "Xc = X")],
  // Variance shares from S, not S².
  ["reduce", "p2", edited("reduce", "p2", "ratio = S ** 2 / (S ** 2).sum()", "ratio = S / S.sum()")],
  // Columns of Vt instead of rows.
  ["reduce", "p2", edited("reduce", "p2", "Xc @ Vt[:k].T", "Xc @ Vt[:, :k]")],
  // A point is its own neighbour.
  ["reduce", "p3", edited("reduce", "p3", "    np.fill_diagonal(D, np.inf)\n", "")],
  // rho from the point itself (distance 0) instead of the nearest other point.
  ["umap", "p1", edited("umap", "p1", "rho[i] = others[others > 0].min()", "rho[i] = row.min()")],
  // Search steps the wrong way: grows sigma when the weights are already too big.
  ["umap", "p1", edited("umap", "p1", "if total > target:  # weights too big: shrink sigma", "if total < target:")],
  // Weights from d, not d − rho: the nearest neighbour no longer gets 1.
  ["umap", "p2", edited("umap", "p2", "np.exp(-max(0.0, dij - rho[i]) / sigma[i])", "np.exp(-dij / sigma[i])")],
  // Adds the two directions: weights above 1.
  ["umap", "p2", edited("umap", "p2", "return W + W.T - W * W.T", "return W + W.T")],
  // Counts every neighbour in Z, not only how far beyond k it ranked.
  ["umap", "p3", edited("umap", "p3", "np.maximum(Rx[np.arange(n)[:, None], nz] - k, 0).sum()", "Rx[np.arange(n)[:, None], nz].sum()")],
  // A point is its own nearest neighbour in Z.
  ["umap", "p3", edited("umap", "p3", "np.argsort(Dz + np.diag(np.full(n, np.inf)), axis=1", "np.argsort(Dz, axis=1")],
  // Counts the point itself as its own nearest neighbour.
  ["hdbscan", "p1", edited("hdbscan", "p1", "[:, min_samples]  # column 0", "[:, min_samples - 1]  # column 0")],
  // Plain distance: ignores the core distances.
  ["hdbscan", "p1", edited("hdbscan", "p1", "M = np.maximum(pdist(Z), np.maximum(core[:, None], core[None, :]))", "M = pdist(Z)")],
  // Never updates the cheapest links, so every point hangs off point 0.
  ["hdbscan", "p2", edited("hdbscan", "p2", "        best[closer] = M[j][closer]\n", "")],
  // Takes the most expensive link.
  ["hdbscan", "p2", edited("hdbscan", "p2", "j = int(np.where(in_tree, np.inf, best).argmin())", "j = int(np.where(in_tree, -np.inf, best).argmax())")],
  // Keeps every group, however small: no noise.
  ["hdbscan", "p3", edited("hdbscan", "p3", "keep = size[group] >= min_size", "keep = size[group] >= 1")],
  // Joins the LONG edges.
  ["hdbscan", "p3", edited("hdbscan", "p3", "        if w <= eps:", "        if w > eps:")],
  // Raw counts instead of shares within the topic.
  ["topic-words", "p1", edited("topic-words", "p1", "tf = C / C.sum(axis=1, keepdims=True)", "tf = C")],
  // idf without the 1 +.
  ["topic-words", "p1", edited("topic-words", "p1", "np.log(1 + A / C.sum(axis=0))", "np.log(A / C.sum(axis=0))")],
  // Leaves the noise documents out of the counts.
  ["topic-words", "p1", edited("topic-words", "p1", "    for d, t in zip(texts, topics):\n", "    for d, t in zip(texts, topics):\n        if t == -1:\n            continue\n")],
  // Penalises the LEAST similar picked word.
  ["topic-words", "p2", edited("topic-words", "p2", ".max(axis=1)", ".min(axis=1)")],
  // Rewards similarity to picked words.
  ["topic-words", "p2", edited("topic-words", "p2", "- diversity * word_sim", "+ diversity * word_sim")],
  // PMI without normalising.
  ["topic-words", "p3", edited("topic-words", "p3", "np.log(pab / (p(a) * p(b))) / -np.log(pab)", "np.log(pab / (p(a) * p(b)))")],
  // Pairs that never co-occur score 0 instead of −1.
  ["topic-words", "p3", edited("topic-words", "p3", "-1.0 if pab == 0", "0.0 if pab == 0")],
  // Diversity over all 10 words, not the top k.
  ["topic-words", "p3", edited("topic-words", "p3", "for w in ws[:k]]", "for w in ws]")],
  // Keywords joined by spaces, not ", ".
  ["llm-names", "p1", edited("llm-names", "p1", '", ".join(keywords)', '" ".join(keywords)')],
  // Parts joined by one newline.
  ["llm-names", "p1", edited("llm-names", "p1", 'return "\\n\\n".join(', 'return "\\n".join(')],
  // Raw counts without the idf.
  ["llm-names", "p2", edited("llm-names", "p2", "V, W = X * idf, C * idf", "V, W = X, C")],
  // Every document compared with topic 0.
  ["llm-names", "p2", edited("llm-names", "p2", "W = W[[classes.index(t) for t in topics]]", "W = W[[0 for t in topics]]")],
  // Least similar first.
  ["llm-names", "p2", edited("llm-names", "p2", "key=lambda i: -sim[i]", "key=lambda i: sim[i]")],
  // Counts ties as beating the own intent.
  ["llm-names", "p3", edited("llm-names", "p3", "(S > own[:, None])", "(S >= own[:, None])")],
  // Topic vectors include the noise documents as a topic.
  ["recap", "p1", edited("recap", "p1", "classes = sorted(set(topics.tolist()) - {-1})\n    return classes, np.array(", "classes = sorted(set(topics.tolist()))\n    return classes, np.array(")],
  // Dot product instead of cosine.
  ["recap", "p1", edited("recap", "p1", "sim = T @ V[i] / (np.linalg.norm(T, axis=1) * np.linalg.norm(V[i]))", "sim = T @ V[i]")],
  // Noise counted as a match.
  ["recap", "p2", edited("recap", "p2", "major.get(t) == yy", "major.get(t, yy) == yy")],
  // Least similar topic.
  ["recap", "p2", edited("recap", "p2", "S.argmax(axis=1)", "S.argmin(axis=1)")],
  // Sample standard deviation.
  ["recap", "p3", edited("recap", "p3", "float(v.std())", "float(v.std(ddof=1))")],
  // Compares means instead of every run.
  ["recap", "p3", edited("recap", "p3", "    if min(a) > max(b):", "    if sum(a) / len(a) > sum(b) / len(b):")],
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
