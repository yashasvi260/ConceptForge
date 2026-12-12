// @vitest-environment node
/**
 * Every deep lesson in Module 08 meets the depth standard, every exercise solution passes its checks while the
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

describe("Module 08 deep lessons are wired", () => {
  it("its steps follow the plan in docs/research/module08-coverage.md", () => {
    expect(steps.map((s) => s.id)).toEqual(["prompt-anatomy", "instructions", "roles", "few-shot", "structured", "cot", "self-consistency", "chaining", "evaluate-prompts"]);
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
  // No default system prompt.
  ["prompt-anatomy", "p1", edited("prompt-anatomy", "p1", 'if not messages or messages[0]["role"] != "system":', "if False:")],
  // Strips the content, as Gemma does: Qwen keeps whitespace.
  ["prompt-anatomy", "p1", edited("prompt-anatomy", "p1", "{m['content']}<|im_end|>", "{m['content'].strip()}<|im_end|>")],
  // Closes the assistant's turn in the generation prompt, so there is nothing left for the model to write.
  ["prompt-anatomy", "p1", edited("prompt-anatomy", "p1", 'text += "<|im_start|>assistant\\n"', 'text += "<|im_start|>assistant\\n<|im_end|>\\n"')],
  // Keeps the role "assistant" instead of "model".
  ["prompt-anatomy", "p2", edited("prompt-anatomy", "p2", 'role = "model" if m["role"] == "assistant" else m["role"]', 'role = m["role"]')],
  // Leaves the whitespace around each message.
  ["prompt-anatomy", "p2", edited("prompt-anatomy", "p2", "{m['content'].strip()}<turn|>", "{m['content']}<turn|>")],
  // Writes the empty thought channel even with thinking on.
  ["prompt-anatomy", "p2", edited("prompt-anatomy", "p2", '("" if enable_thinking else "<|channel>thought\\n<channel|>")', '"<|channel>thought\\n<channel|>"')],
  // Opens a system turn only when a system message is given, ignoring the thinking switch.
  ["prompt-anatomy", "p2", edited("prompt-anatomy", "p2", "if enable_thinking or (msgs and", "if (msgs and")],
  // Counts a token where it ends instead of where it starts.
  ["prompt-anatomy", "p3", edited("prompt-anatomy", "p3", "for start, _ in offsets:", "for _, start in offsets:")],
  // Forgets that offsets are in the templated text.
  ["prompt-anatomy", "p3", edited("prompt-anatomy", "p3", "i = start - content_start", "i = start")],
  // Separators belong to the part before them.
  ["prompt-anatomy", "p3", edited("prompt-anatomy", "p3", 'spans = [("instruction", 0, cat), ("categories", cat, ans)]', 'cat, ans = cat + 2, ans + 2\n    spans = [("instruction", 0, cat), ("categories", cat, ans)]')],
  // Ignores the order it was given.
  ["instructions", "p1", edited("instructions", "p1", "order = range(len(labels)) if order is None else order", "order = range(len(labels))")],
  // Puts the guard after the format line.
  ["instructions", "p1", edited("instructions", "p1", 'body = HEAD + lines + (GUARD if guard else "") + ANSWER', 'body = HEAD + lines + ANSWER + (GUARD if guard else "")')],
  // Message first, but the output indicator after a blank line as in the usual layout.
  ["instructions", "p1", edited("instructions", "p1", 'return f"Message: {message}\\n\\n{body}\\nCategory:"', 'return f"Message: {message}\\n\\n{body}\\n\\nCategory:"')],
  // Substring match: declined_cash_withdrawal counts as declined.
  ["instructions", "p2", edited("instructions", "p2", 'pattern = r"(?<![a-z_])" + label.replace("_", "[_ ]") + r"(?![a-z_])"', 'pattern = label.replace("_", "[_ ]")')],
  // Takes the category mentioned last.
  ["instructions", "p2", edited("instructions", "p2", "return min(found)[1] if found else None", "return max(found)[1] if found else None")],
  // Case-sensitive.
  ["instructions", "p2", edited("instructions", "p2", "text = answer.lower()", "text = answer")],
  // Underscores only: "lost card" is missed.
  ["instructions", "p2", edited("instructions", "p2", 'label.replace("_", "[_ ]")', "label")],
  // Counts only answers that flipped between right and wrong as changed.
  ["instructions", "p3", edited("instructions", "p3", "changed = sum(p != q for p, q in zip(a, b))", "changed = sum((p == t) != (q == t) for p, q, t in zip(a, b, y))")],
  // "Right in at least one" computed as right in all.
  ["instructions", "p3", edited("instructions", "p3", '"any_right": sum(any(p == t', '"any_right": sum(all(p == t')],
  // Examples inline separated by blank lines, unlike Module 06's prompt.
  ["roles", "p1", edited("roles", "p1", '"\\n".join(f"{ask(m)} {a}"', '"\\n\\n".join(f"{ask(m)} {a}"')],
  // The example's assistant turn repeats the indicator ("Letter: A") instead of the answer alone.
  ["roles", "p1", edited("roles", "p1", '{"role": "assistant", "content": a}', '{"role": "assistant", "content": f"{indicator} {a}"}')],
  // Instructions repeated in the last user turn.
  ["roles", "p1", edited("roles", "p1", 'return msgs + [{"role": "user", "content": ask(message)}]', 'return msgs + [{"role": "user", "content": f"{instructions}\\n\\n{ask(message)}"}]')],
  // Greedy content: one turn swallows the rest.
  ["roles", "p2", edited("roles", "p2", 'r"<\\|im_start\\|>(\\w+)\\n(.*?)<\\|im_end\\|>\\n"', 'r"<\\|im_start\\|>(\\w+)\\n(.*)<\\|im_end\\|>\\n"')],
  // Without DOTALL, content spanning lines is missed.
  ["roles", "p2", edited("roles", "p2", "re.findall(TURN[model], text, flags=re.DOTALL)", "re.findall(TURN[model], text)")],
  // Keeps Gemma's "model" role.
  ["roles", "p2", edited("roles", "p2", '"assistant" if role == "model" else role', "role")],
  // Strips the content, losing Qwen's whitespace.
  ["roles", "p2", edited("roles", "p2", '"content": content}', '"content": content.strip()}')],
  // One pass: removing a marker can leave a new one.
  ["roles", "p3", edited("roles", "p3", "while any(m in text for m in markers):\n        for m in markers:\n            text", "for m in markers:\n        if True:\n            text")],
  // Cleans the system message too.
  ["roles", "p3", edited("roles", "p3", 'm if m["role"] == "system" else ', "")],
  // Dot product without normalising: long vectors win.
  ["few-shot", "p1", edited("few-shot", "p1", "Q = queries / np.linalg.norm(queries, axis=1, keepdims=True)\n    P = pool / np.linalg.norm(pool, axis=1, keepdims=True)", "Q, P = queries, pool")],
  // Least similar first.
  ["few-shot", "p1", edited("few-shot", "p1", "np.argsort(-(Q @ P.T)", "np.argsort((Q @ P.T)")],
  // A tie goes to the smallest category id, not the most similar example.
  ["few-shot", "p2", edited("few-shot", "p2", "return next(l for l in labels if c[l] == best)", "return min(l for l in labels if c[l] == best)")],
  // Share per query averaged over queries is fine for fixed k, but "covered" as a share instead of a count is not.
  ["few-shot", "p2", edited("few-shot", "p2", '"covered": sum(t in ls for ls, t in zip(labels, y)),', '"covered": sum(t in ls for ls, t in zip(labels, y)) / len(y),')],
  // With replacement.
  ["few-shot", "p2", edited("few-shot", "p2", "return 1 - math.comb(pool - per_category, k) / math.comb(pool, k)", "return 1 - (1 - per_category / pool) ** k")],
  // Most similar first: the nearest example ends up far from the query.
  ["few-shot", "p3", edited("few-shot", "p3", "return picked[::-1]", "return picked")],
  // Ignores per_category.
  ["few-shot", "p3", edited("few-shot", "p3", "if count.get(c, 0) < per_category:", "if count.get(c, 0) < 1:")],
  // No fence step: fenced answers are only found as the last block.
  ["structured", "p1", edited("structured", "p1", 're.sub(r"\\s*```$", "", re.sub(r"^```(?:json)?\\s*", "", output.strip(), flags=re.I))', "output.strip()")],
  // The first block instead of the last: a reasoning answer's example JSON wins.
  ["structured", "p1", edited("structured", "p1", 'end, depth = output.rfind("}"), 0', 'end, depth = output.find("}"), 0')],
  // isinstance: True passes as a number.
  ["structured", "p2", edited("structured", "p2", "return type(x) in (int, float)", "return isinstance(x, (int, float))")],
  // Ignores enum: "payment" passes.
  ["structured", "p2", edited("structured", "p2", 'if "enum" in schema and x not in schema["enum"]:', "if False:")],
  // Missing keys go unreported.
  ["structured", "p2", edited("structured", "p2", 'found += [f"{path}: {k} is missing" for k in schema.get("required", []) if k not in x]', "pass")],
  // No whitespace between parts: pretty-printed JSON is rejected.
  ["structured", "p3", edited("structured", "p3", 's = s.lstrip(" \\t\\n")', "s = s")],
  // A lone minus sign can't start a number.
  ["structured", "p3", edited("structured", "p3", 'alts.append((r"-|-?\\d+(\\.\\d*)?", r"-?\\d+(\\.\\d+)?"))', 'alts.append((r"-?\\d+(\\.\\d*)?", r"-?\\d+(\\.\\d+)?"))')],
  // Allowed probabilities not renormalised.
  ["structured", "p4", edited("structured", "p4", "return [(t, p / sum(q for _, q in allowed)) for t, p in allowed]", "return allowed")],
  // Every difference from the top choice counted as the schema's doing.
  ["structured", "p4", edited("structured", "p4", "if token != top[0][0] and not can_continue(text + top[0][0], schema):", "if token != top[0][0]:")],
  // The reasoning keeps its surrounding whitespace.
  ["cot", "p1", edited("cot", "p1", "{reasoning.strip()}", "{reasoning}")],
  // Without cot, the solution is still shown.
  ["cot", "p1", edited("cot", "p1", 'steps = e["solution"] + "\\n" if cot else ""', 'steps = e["solution"] + "\\n"')],
  // Examples separated by one newline, not a blank line.
  ["cot", "p1", edited("cot", "p1", 'return "\\n\\n".join(blocks', 'return "\\n".join(blocks')],
  // Thousands commas left in: "1,200" can't be read.
  ["cot", "p2", edited("cot", "p2", 'return float(s.replace("$", "").replace(",", "").rstrip("%"))', 'return float(s.replace("$", "").rstrip("%").split(",")[0])')],
  // Negative numbers lose their sign.
  ["cot", "p2", edited("cot", "p2", 're.findall("-?" + NUM, text)', "re.findall(NUM, text)")],
  // No marker: the first number instead of the last.
  ["cot", "p2", edited("cot", "p2", "return value(m.group(1)) if m else last_number(text)", "return value(m.group(1)) if m else first_number(text)")],
  // Case-sensitive marker.
  ["cot", "p2", edited("cot", "p2", ", flags=re.I)", ")")],
  // x isn't multiplication.
  ["cot", "p3", edited("cot", "p3", 're.sub("[x×]", "*", expr)', 'expr.replace("×", "*")')],
  // % only ever as a share.
  ["cot", "p3", edited("cot", "p3", "for pct in (True, False))", "for pct in (True,))")],
  // Exact float comparison: 3 x 0.1 = 0.3 fails.
  ["cot", "p3", edited("cot", "p3", "abs(calc(m.group(1), pct) - operand(m.group(2), pct)) < 1e-9 * max(1, abs(operand(m.group(2), pct)))", "calc(m.group(1), pct) == operand(m.group(2), pct)")],
  // Lost counted as any answer wrong in b.
  ["cot", "p4", edited("cot", "p4", '"lost": sum(x and not y for x, y in zip(a, b))', '"lost": sum(not y for y in b)')],
  // Ratio the wrong way round.
  ["cot", "p4", edited("cot", "p4", '"times": mb / ma', '"times": ma / mb')],
  // Currency codes compared as written: "gbp" and "GBP" vote apart.
  ["self-consistency", "p1", edited("self-consistency", "p1", 'x["currency"].upper() if x["currency"] else None', 'x["currency"]')],
  // An unreadable answer votes for None, which looks like "no amount".
  ["self-consistency", "p1", edited("self-consistency", "p1", "return [a[j] for a in answers if a is not None]", "return [a[j] if a else None for a in answers]")],
  // A null amount isn't counted as a vote.
  ["self-consistency", "p1", edited("self-consistency", "p1", "return [a[j] for a in answers if a is not None]", "return [a[j] for a in answers if a is not None and a[j] is not None]")],
  // Ties broken alphabetically instead of by the value seen first.
  ["self-consistency", "p1", edited("self-consistency", "p1", "collections.Counter(values).most_common(1)[0][0]", "max(sorted(set(values), key=str), key=values.count)")],
  // A tie counted as a win.
  ["self-consistency", "p2", edited("self-consistency", "p2", "w if 2 * r > k else w / 2 if 2 * r == k else 0", "w if 2 * r >= k else 0")],
  // A tie counted as a loss.
  ["self-consistency", "p2", edited("self-consistency", "p2", "w if 2 * r > k else w / 2 if 2 * r == k else 0", "w if 2 * r > k else 0")],
  // The first "category": instead of the last (reasoning can mention the key before the answer).
  ["self-consistency", "p3", edited("self-consistency", "p3", "VALUE.match(out, keys[-1].end())", "VALUE.match(out, keys[0].end())")],
  // Only tokens that start inside the value: misses ' "fraud'.
  ["self-consistency", "p3", edited("self-consistency", "p3", "if pos < end and pos + n > start:", "if start <= pos < end:")],
  // A token that ends where the value starts counted as part of it.
  ["self-consistency", "p3", edited("self-consistency", "p3", "if pos < end and pos + n > start:", "if pos < end and pos + n >= start:")],
  // Unreadable samples agree with an unreadable temperature-0 answer.
  ["self-consistency", "p4", edited("self-consistency", "p4", "return 0 if greedy is None else", "return sum(s is None for s in samples) if greedy is None else")],
  // A tie counted as right scoring higher.
  ["self-consistency", "p4", edited("self-consistency", "p4", "(r > w) + (r == w) / 2", "(r >= w)")],
  // Most confident sent to review first.
  ["self-consistency", "p4", edited("self-consistency", "p4", "key=lambda i: scores[i])", "key=lambda i: -scores[i])")],
  // Fills slots one after another, so a message containing "{json}" gets filled too.
  ["chaining", "p1", edited("chaining", "p1", "    return re.sub(r\"\\{(\\w+)\\}\", lambda m: str(values[m.group(1)]), template)", "    for k, v in values.items(): template = template.replace(\"{\" + k + \"}\", str(v))\n    return template")],
  // Accepts a value that has no slot.
  ["chaining", "p1", edited("chaining", "p1", "if slots != set(values):", "if not slots <= set(values):")],
  // JSON with spaces: not what the chain sent.
  ["chaining", "p1", edited("chaining", "p1", "json.dumps(dict(zip(FIELDS, x)), separators=(\",\", \":\"))", "json.dumps(dict(zip(FIELDS, x)))")],
  // Checks an amount only when there is one: a missing amount gets through.
  ["chaining", "p2", edited("chaining", "p2", "(x[1] not in numbers(message)) if named else (x[1] is not None)", "x[1] is not None and x[1] not in numbers(message)")],
  // Checks a currency only when there is one: a missing currency gets through.
  ["chaining", "p2", edited("chaining", "p2", "(x[2] not in named) if named else (x[2] is not None)", "x[2] is not None and x[2] not in named")],
  // Digits only: "fifty euros" has no 50.
  ["chaining", "p2", edited("chaining", "p2", "(x[1] not in numbers(message)) if named", "(x[1] not in {float(n.replace(\",\", \"\")) for n in re.findall(r\"\\d[\\d,]*\", message)}) if named")],
  // Runs step 2 before checking step 1's answer.
  ["chaining", "p3", edited("chaining", "p3", "    problems = check(message, x)\n    if problems:\n        return \"to a person\", problems\n    reply = step2(step2_prompt(message, x))", "    reply = step2(step2_prompt(message, x)) if x else None\n    problems = check(message, x)\n    if problems:\n        return \"to a person\", problems")],
  // A sentence ends only at a full stop.
  ["chaining", "p3", edited("chaining", "p3", "r\"(?<=[.!?])\\s+\"", "r\"(?<=\\.)\\s+\"")],
  // Asks for the amount even when there is none.
  ["chaining", "p3", edited("chaining", "p3", "if x[1] is not None and x[1] not in said:", "if x[1] not in said:")],
  // Keeps the worst states.
  ["chaining", "p4", edited("chaining", "p4", "key=lambda c: -value(c[0])", "key=lambda c: value(c[0])")],
  // The same numbers reached twice count twice.
  ["chaining", "p4", edited("chaining", "p4", "seen.setdefault(tuple(round(x, 6) for x in n), (n, path + (step,)))", "seen.setdefault(len(seen), (n, path + (step,)))")],
  // Keeps the first b states found instead of the best b.
  ["chaining", "p4", edited("chaining", "p4", "level = sorted(seen.values(), key=lambda c: -value(c[0]))[:b]", "level = list(seen.values())[:b]")],
  // Two numbers left scored by closeness, not by whether they make 24.
  ["chaining", "p4", edited("chaining", "p4", "if len(nums) == 2:", "if len(nums) == 0:")],
  // The plain normal interval: zero width at 8 of 8.
  ["evaluate-prompts", "p1", edited("evaluate-prompts", "p1", "centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)\n    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)", "centre, half = p, Z * math.sqrt(p * (1 - p) / n)")],
  // Ranks least right first.
  ["evaluate-prompts", "p1", edited("evaluate-prompts", "p1", "key=lambda r: -r[1]", "key=lambda r: r[1]")],
  // One-sided p-value.
  ["evaluate-prompts", "p2", edited("evaluate-prompts", "p2", "min(1.0, 2 * tail)", "tail")],
  // Not capped at 1: an even split gives more than 1.
  ["evaluate-prompts", "p2", edited("evaluate-prompts", "p2", "min(1.0, 2 * tail)", "2 * tail")],
  // Counts every query, not only the ones where the prompts differ.
  ["evaluate-prompts", "p2", edited("evaluate-prompts", "p2", "n = only_a + only_b", "n = len(a)")],
  // Unpaired standard error inside the paired interval.
  ["evaluate-prompts", "p2", edited("evaluate-prompts", "p2", "se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))", "se = math.sqrt(sum(a) / len(a) * (1 - sum(a) / len(a)) / len(a) + sum(b) / len(b) * (1 - sum(b) / len(b)) / len(b))")],
  // Unpaired resampling that keeps the pairing.
  ["evaluate-prompts", "p3", edited("evaluate-prompts", "p3", "j = i if paired else rng.choices(range(n), k=n)", "j = i")],
  // Resampling without replacement: every resample is the same test set.
  ["evaluate-prompts", "p3", edited("evaluate-prompts", "p3", "i = rng.choices(range(n), k=n)", "i = rng.sample(range(n), n)")],
  // The 0th and 100th percentiles.
  ["evaluate-prompts", "p3", edited("evaluate-prompts", "p3", "return diffs[int(0.025 * reps)], diffs[math.ceil(0.975 * reps) - 1]", "return diffs[0], diffs[-1]")],
  // A tie goes to the last prompt.
  ["evaluate-prompts", "p4", edited("evaluate-prompts", "p4", "(sum(rows[i][q] for q in dev), -i)", "(sum(rows[i][q] for q in dev), i)")],
  // Scores the chosen prompt on the half it was chosen on twice.
  ["evaluate-prompts", "p4", edited("evaluate-prompts", "p4", "sum(rows[best][q] for q in other) / len(other)", "sum(rows[best][q] for q in dev) / len(dev)")],
  // Bonferroni: every p-value against alpha / m.
  ["evaluate-prompts", "p4", edited("evaluate-prompts", "p4", "if p > alpha / (len(ps) - i):", "if p > alpha / len(ps):")],
  // Doesn't stop at the first failure.
  ["evaluate-prompts", "p4", edited("evaluate-prompts", "p4", "    for i, p in enumerate(sorted(ps)):\n        if p > alpha / (len(ps) - i):\n            return i\n    return len(ps)", "    return sum(p <= alpha / (len(ps) - i) for i, p in enumerate(sorted(ps)))")],
  // The same variance under both hypotheses.
  ["evaluate-prompts", "p4", edited("evaluate-prompts", "p4", "z_beta * math.sqrt(d - delta ** 2)", "z_beta * math.sqrt(d)")],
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
