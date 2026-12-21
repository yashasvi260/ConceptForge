// @vitest-environment node
/**
 * Every deep lesson in Module 09 meets the depth standard, every exercise solution passes its checks while the
 * untouched starter fails them cleanly, and every worked-example table is exactly what its script prints.
 * Runs real Python (Pyodide, same release as the page).
 */
import type { PyodideInterface } from "pyodide";
import { beforeAll, describe, expect, it } from "vitest";
import { validateDeep } from "../../../core/deep";
import { loadNodePyodide } from "../../../py/nodePyodide";
import { runInPyodide } from "../../../py/runCore";
import { steps } from "../steps";
import { content } from ".";

const deepData = content.data;
const WORKED = import.meta.glob("./worked/*.py", { query: "?raw", import: "default", eager: true }) as Record<string, string>;

let py: PyodideInterface;
beforeAll(async () => {
  py = await loadNodePyodide();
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

describe("Module 09 deep lessons are wired", () => {
  it("its steps follow the plan in docs/research/module09-coverage.md (built so far)", () => {
    const plan = ["search-task", "bm25", "dense", "chunking", "vector-index", "hybrid", "rerank", "query-rewrite", "grounded-answers"];
    expect(steps.map((s) => s.id)).toEqual(plan.slice(0, steps.length));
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
  // Recall over the retrieved relevant documents instead of all relevant ones.
  ["search-task", "p1", edited("search-task", "p1", "/ len(relevant)\n\ndef precision_at_k", "/ max(1, len(set(ranking[:k]) & set(relevant)))\n\ndef precision_at_k")],
  // Precision over the relevant documents instead of K.
  ["search-task", "p1", edited("search-task", "p1", "& set(relevant)) / k", "& set(relevant)) / len(relevant)")],
  // Ranks counted from 0.
  ["search-task", "p1", edited("search-task", "p1", "            return 1 / r", "            return 1 / (r + 1)")],
  // AP divided by the relevant documents that were retrieved.
  ["search-task", "p1", edited("search-task", "p1", "    return total / len(relevant)", "    return total / max(hits, 1)")],
  // AP from the reciprocal ranks instead of precision at each relevant rank.
  ["search-task", "p1", edited("search-task", "p1", "            total += hits / r", "            total += 1 / r")],
  // Discount off by one rank: log2(r + 2).
  ["search-task", "p2", edited("search-task", "p2", "for r, g in enumerate(gains, start=1)", "for r, g in enumerate(gains, start=2)")],
  // Ideal ranking from the retrieved documents only.
  ["search-task", "p2", edited("search-task", "p2", "ideal = dcg(sorted(grades.values(), reverse=True)[:k])", "ideal = dcg(sorted([grades.get(d, 0) for d in ranking[:k]], reverse=True))")],
  // Exponential gain instead of the grade.
  ["search-task", "p2", edited("search-task", "p2", "    got = dcg([grades.get(d, 0) for d in ranking[:k]])", "    got = dcg([2 ** grades.get(d, 0) - 1 for d in ranking[:k]])")],
  // Ties broken by paragraph order instead of the fixed shuffle.
  ["search-task", "p3", edited("search-task", "p3", "key=lambda i: (-scores[i], POS[i])", "key=lambda i: -scores[i]")],
  // Stop words kept.
  ["search-task", "p3", edited("search-task", "p3", " if t not in STOP}", "}")],
  // Not lower-cased: capitalised words (Warsaw, Sigismund) never match.
  ["search-task", "p3", edited("search-task", "p3", "re.findall(r\"[a-z0-9]+\", text.lower())", "re.findall(r\"[a-z0-9]+\", text)")],
  // idf: Robertson's original form (negative for common words).
  ["bm25", "p1", edited("bm25", "p1", "math.log(1 + (N - df + 0.5) / (df + 0.5))", "math.log((N - df + 0.5) / (df + 0.5))")],
  // df from total occurrences instead of documents.
  ["bm25", "p1", edited("bm25", "p1", "    df = len(INDEX.get(term, {}))", "    df = sum(INDEX.get(term, {}).values())")],
  // Each occurrence counted as 1: no term frequencies.
  ["bm25", "p1", edited("bm25", "p1", "postings[i] = postings.get(i, 0) + 1", "postings[i] = 1")],
  // No saturation: plain tf.
  ["bm25", "p2", edited("bm25", "p2", "scores[i] += w * (tf * (k1 + 1) / (tf + k1 * norm))", "scores[i] += w * (tf / norm)")],
  // Length factor upside down: long paragraphs favoured.
  ["bm25", "p2", edited("bm25", "p2", "norm = 1 - b + b * len(DOCS[i]) / AVGDL", "norm = 1 - b + b * AVGDL / len(DOCS[i])")],
  // Repeated question words counted once per repetition.
  ["bm25", "p2", edited("bm25", "p2", "for t in sorted(set(tokens(question))):", "for t in tokens(question):")],
  // Tuned on half B (the held-out half).
  ["bm25", "p3", edited("bm25", "p3", "key=lambda kb: mrr(A, *kb))", "key=lambda kb: mrr(B, *kb))")],
  // Reports the tuned half's score as the held-out score.
  ["bm25", "p3", edited("bm25", "p3", "return (k1, b), mrr(A, k1, b), mrr(B, k1, b)", "return (k1, b), mrr(A, k1, b), mrr(A, k1, b)")],
  // Lowest score first.
  ["search-task", "p3", edited("search-task", "p3", "(-scores[i], POS[i])", "(scores[i], POS[i])")],
  // Vectors left at their int8 scale: dot products are no longer cosines.
  ["dense", "p1", edited("dense", "p1", "    return codes / np.linalg.norm(codes, axis=1, keepdims=True)", "    return codes / 127")],
  // Lowest cosine first.
  ["dense", "p1", edited("dense", "p1", "np.argsort(-cos, kind=\"stable\")", "np.argsort(cos, kind=\"stable\")")],
  // The k best, but in ascending order (best last).
  ["dense", "p1", edited("dense", "p1", "np.argsort(-cos, kind=\"stable\")[:k]", "np.argsort(cos, kind=\"stable\")[-k:]")],
  // The gold paragraph counted as scoring above itself: every rank one too high.
  ["dense", "p2", edited("dense", "p2", "return [1 + int((S[i] > S[i, g]).sum())", "return [1 + int((S[i] >= S[i, g]).sum())")],
  // "Right at rank 1" counted even when the other ranker is also right.
  ["dense", "p2", edited("dense", "p2", "a_alone = sum(x == 1 and y != 1 for x, y in zip(a, b))", "a_alone = sum(x == 1 for x, y in zip(a, b))")],
  // Mean cosine instead of the best one.
  ["dense", "p3", edited("dense", "p3", "(Q @ DOCS.T).max(axis=1)", "(Q @ DOCS.T).mean(axis=1)")],
  // Ties counted as wins.
  ["dense", "p3", edited("dense", "p3", "(a > u) + 0.5 * (a == u)", "(a >= u)")],
  // Windows step by the full size: overlap ignored.
  ["chunking", "p1", edited("chunking", "p1", "    step = max(1, round(size * (1 - overlap)))", "    step = size")],
  // Last window dropped when it would run past the end.
  ["chunking", "p1", edited("chunking", "p1", "        chunks.append((words[s0][0], words[min(s0 + size, len(words)) - 1][1]))", "        if s0 + size > len(words):\n            break\n        chunks.append((words[s0][0], words[s0 + size - 1][1]))")],
  // Any overlap with the answer counts as a hit.
  ["chunking", "p1", edited("chunking", "p1", "chunk[1] <= s and e <= chunk[2]", "chunk[1] < e and s < chunk[2]")],
  // Sentences added before checking the limit: chunks run over it.
  ["chunking", "p2", edited("chunking", "p2", "        if cur and n + k > size:", "        if cur and n > size:")],
  // A chunk that doesn't fit is skipped and the next one tried.
  ["chunking", "p3", edited("chunking", "p3", "        if used + lengths[c] > budget:\n            break", "        if used + lengths[c] > budget:\n            continue")],
  // The first chunk is always passed on, whatever its length.
  ["chunking", "p3", edited("chunking", "p3", "        if used + lengths[c] > budget:", "        if out and used + lengths[c] > budget:")],
  // hit@k counting "no hit in the top 50" (rank 0) as a hit.
  ["chunking", "p3", edited("chunking", "p3", "sum(0 < r[0] <= k for r in rows)", "sum(r[0] <= k for r in rows)")],
  // Storage priced as float64.
  ["vector-index", "p1", edited("vector-index", "p1", "return n * dim * 4, n * dim", "return n * dim * 8, n * dim")],
  // Worst first instead of best first.
  ["vector-index", "p1", edited("vector-index", "p1", "key=lambda j: (-s[j], j)", "key=lambda j: (s[j], j)")],
  // Comparisons counted as the results returned, not the paragraphs scored.
  ["vector-index", "p1", edited("vector-index", "p1", "[:k], len(ids)", "[:k], k")],
  // Paragraphs scored without being counted.
  ["vector-index", "p2", edited("vector-index", "p2", "            n += 1\n", "")],
  // Stops as soon as W is full, without checking whether the candidate could still improve it.
  ["vector-index", "p2", edited("vector-index", "p2", "if len(W) >= ef and s < W[0][0]:", "if len(W) >= ef:")],
  // Post-filtering that forgets to drop what isn't allowed.
  ["vector-index", "p3", edited("vector-index", "p3", "[i for i in ids if i in allowed][:10]", "ids[:10]")],
  // A "filtered" walk with no filter.
  ["vector-index", "p3", edited("vector-index", "p3", "keep=lambda i: i in allowed", "keep=None")],
  // Min-max divided by the maximum only (cosines can be negative, so this isn't [0, 1]).
  ["hybrid", "p1", edited("hybrid", "p1", "return (s - s.min()) / (s.max() - s.min())", "return s / s.max()")],
  // The weight on the wrong side: alpha goes to BM25.
  ["hybrid", "p1", edited("hybrid", "p1", "return alpha * NORM[norm](DENSE[qi]) + (1 - alpha) * NORM[norm](BM25[qi])", "return alpha * NORM[norm](BM25[qi]) + (1 - alpha) * NORM[norm](DENSE[qi])")],
  // z-score without centring.
  ["hybrid", "p1", edited("hybrid", "p1", "return (s - s.mean()) / s.std()", "return s / s.std()")],
  // RRF over scores instead of ranks.
  ["hybrid", "p2", edited("hybrid", "p2", "return 1 / (k + ranks(BM25[qi])) + 1 / (k + ranks(DENSE[qi]))", "return 1 / (k + BM25[qi]) + 1 / (k + DENSE[qi])")],
  // Ranks counted from 0.
  ["hybrid", "p2", edited("hybrid", "p2", "np.arange(1, len(s) + 1)", "np.arange(len(s))")],
  // Lowest score ranked first.
  ["hybrid", "p2", edited("hybrid", "p2", "np.lexsort((POS, -s))", "np.lexsort((POS, s))")],
  // Tuned on half B.
  ["hybrid", "p3", edited("hybrid", "p3", "key=lambda a: mrr(norm, a, A))", "key=lambda a: mrr(norm, a, B))")],
  // Reports the tuned half's score as the held-out score.
  ["hybrid", "p3", edited("hybrid", "p3", "return best, mrr(norm, best, A), mrr(norm, best, B)", "return best, mrr(norm, best, A), mrr(norm, best, A)")],
  // One-sided p.
  ["hybrid", "p3", edited("hybrid", "p3", "p = 2 * sum(", "p = sum(")],
  // Questions both get right counted as discordant.
  ["hybrid", "p3", edited("hybrid", "p3", "a = sum(p <= k < q for p, q in zip(x, y))", "a = sum(p <= k for p, q in zip(x, y))")],
  // Refuses at or below the cut instead of below it.
  ["dense", "p3", edited("dense", "p3", "sum(s < cut for s in scores)", "sum(s <= cut for s in scores)")],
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
