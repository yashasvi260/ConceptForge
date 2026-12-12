#!/usr/bin/env node
// Derives Module 08's lesson file (labs, worked examples and exercises) from the recordings. Selects and rearranges
// only: no number is edited.
//   node scripts/record-m08-templates.mjs     (chat templates and tokens, Hugging Face tokenizers in Docker)
//   node scripts/make-m08-gsm8k-data.mjs      (the GSM8K sample)
//   node scripts/record-m08-instructions.mjs  (lesson 2's prompt variants, Ollama)
//   node scripts/make-m08-lesson-data.mjs
// Module 06's recorded Ollama runs (scripts/record-m06-llm.mjs) supply the classification prompts and their results.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const DATA = resolve(import.meta.dirname, "../src/subjects/08-prompt-engineering/data");
const M06 = resolve(import.meta.dirname, "../src/subjects/06-text-classification/data");
const read = (dir, f) => JSON.parse(readFileSync(resolve(dir, f), "utf8"));
const T = read(DATA, "templates.json"), L = read(M06, "llm.json"), B = read(M06, "banking.json"), V = read(M06, "m06.json");
const ids = B.labels.map((l) => l.id);
const test = B.queries.filter((q) => q.split === "test");

const anatomy = {}, samples = {};
for (const [model, kinds] of Object.entries(T.anatomy)) {
  const { _sample, ...rest } = kinds;
  anatomy[model] = rest;
  samples[model] = _sample;
}
const runs = {};
for (const [model, m] of Object.entries(L.models)) {
  runs[model] = {};
  for (const kind of Object.keys(L.prompts)) {
    const r = m.runs[`${kind}/test`];
    runs[model][kind] = { out: r.map((x) => x.out), pt: r.map((x) => x.pt), et: r.map((x) => x.et), ms: r.map((x) => x.ms) };
  }
}
// Lesson 2: prompts that each change one thing (scripts/record-m08-instructions.mjs)
const I = read(DATA, "instructions.json");
const iruns = {};
for (const [model, m] of Object.entries(I.models)) {
  iruns[model] = {};
  for (const [key, r] of Object.entries(m.runs)) iruns[model][key] = { out: r.map((x) => x.out), pt: r.map((x) => x.pt), et: r.map((x) => x.et), ms: r.map((x) => x.ms) };
}
// Lesson 4: Module 06's 400 training queries (the pool examples are chosen from) and the MiniLM vectors of the
// training and test queries, as Module 06 stored them (int8 × scale; its rows 0–399 train, 600–999 test).
if (JSON.stringify(V.texts.test) !== JSON.stringify(test.map((q) => q.text))) throw new Error("m06.json test order differs");
const raw = Buffer.from(V.vectors.int8_b64, "base64"), dim = V.vectors.dim;
const vectors = { model: V.vectors.model, dim, scale: V.vectors.scale, rows: "train 0–399, test 400–799",
  int8_b64: Buffer.concat([raw.subarray(0, 400 * dim), raw.subarray(600 * dim, 1000 * dim)]).toString("base64") };
// Lesson 5: the 8-ticket extraction recordings (16 prompt combinations × 8 tickets × 4 samples per model, Ollama
// 0.40.18; sample 0 at temperature 0 with token log-probabilities, samples 1–3 at 0.8). Outputs, output-token
// counts and Ollama's total_duration (ms, used by lesson 6) for every run; tokens only for the temperature-0 runs of
// the two direct schema combinations without a system message (role on repeats them), and of three reasoning-field
// runs: qwen's x3 and x5, where the schema cut into its answer, and gemma's x3 for contrast. Log-probabilities are as recorded: the model's own, before the schema's mask.
// Lesson 7: every temperature-0 run's tokens as [lengths, log-probabilities] (the lengths slice the output text, which
// the tokens join back to exactly), so a field's value can be given a probability.
const task = read(DATA, "task.json");
const extraction = { ollama: null, task, runs: {}, steps: {}, lp: {} };
const STEP_COMBOS = ["r0f0c0s1", "r0f1c0s1"];
const STEP_COT = { "gemma4:12b": ["x3"], "qwen2.5-coder:1.5b": ["x3", "x5"] };
for (const f of ["experiment.json", "experiment-small.json"]) {
  const E = read(resolve(DATA, "recordings"), f);
  extraction.ollama ??= E.ollamaVersion;
  if (E.ollamaVersion !== extraction.ollama) throw new Error("Ollama versions differ");
  const runs = (extraction.runs[E.model] = {}), st = (extraction.steps[E.model] = {}), lp = (extraction.lp[E.model] = {});
  for (const r of E.items) {
    const [combo, ticket, sample] = r.key.split(":");
    const t = task.tickets.findIndex((x) => x.id === ticket), s = Number(sample.slice(1));
    runs[combo] ??= { out: [], et: [], ms: [] };
    runs[combo].out[t * 4 + s] = r.output;
    runs[combo].et[t * 4 + s] = r.evalCount;
    runs[combo].ms[t * 4 + s] = r.durationMs;
    if (s === 0) {
      if (r.tokens.map((x) => x.token).join("") !== r.output) throw new Error(`tokens don't join to the output: ${E.model} ${r.key}`);
      (lp[combo] ??= [])[t] = [r.tokens.map((x) => x.token.length), r.tokens.map((x) => x.logprob)];
    }
    if (s === 0 && (STEP_COMBOS.includes(combo) || (combo === "r0f0c1s1" && STEP_COT[E.model].includes(ticket)))) st[`${combo}:${ticket}`] = r.tokens.map((x) => [x.token, x.logprob, x.top.map((y) => [y.token, y.logprob])]);
  }
  for (const [c, r] of Object.entries(runs)) if (r.out.length !== 32 || r.out.includes(undefined)) throw new Error(`incomplete ${E.model} ${c}`);
}
// Lesson 8: the two-step chain recorded from gemma4:12b at temperature 0. Step 1 is the same prompt as the extraction
// combination r1f1c0s1 (role, examples, schema) and its answers are the same text as that run's sample 0, so only the
// lengths are kept for it; step 2's prompts and replies are kept whole. tokens: [step 1 prompt, step 1 output,
// step 2 prompt, step 2 output]; ms: Ollama's total_duration of each step.
const C = read(resolve(DATA, "recordings"), "chain.json");
if (C.model !== "gemma4:12b" || C.ollamaVersion !== extraction.ollama) throw new Error("chain.json: unexpected model or Ollama version");
const chainItem = (id, n) => C.items.find((i) => i.key === `chain:${id}:${n}`) ?? (() => { throw new Error(`chain.json: no ${id}:${n}`); })();
extraction.chain = { model: C.model, prompts: [], replies: [], tokens: [], ms: [] };
task.tickets.forEach((t, i) => {
  const [s1, s2] = [chainItem(t.id, 1), chainItem(t.id, 2)];
  if (s1.output !== extraction.runs[C.model].r1f1c0s1.out[i * 4]) throw new Error(`chain step 1 differs from r1f1c0s1 sample 0: ${t.id}`);
  extraction.chain.prompts.push(s2.prompt);
  extraction.chain.replies.push(s2.output);
  extraction.chain.tokens.push([s1.promptEvalCount, s1.evalCount, s2.promptEvalCount, s2.evalCount]);
  extraction.chain.ms.push([s1.durationMs, s2.durationMs]);
});
// Lesson 6: the GSM8K sample (scripts/make-m08-gsm8k-data.mjs): 200 test problems and 8 worked training examples,
// text and reference answers only (no model answered them).
const gsm8k = read(DATA, "gsm8k.json");
const out = {
  templates: { versions: T.versions, models: T.models },
  anatomy, samples,
  // Module 06's classification prompts, sent to Ollama as one user message each, and what came back
  m06: { ollama: L.ollama, prompts: L.prompts, labels: ids, descriptions: B.labels.map((l) => l.description), test: { texts: test.map((q) => q.text), y: test.map((q) => ids.indexOf(q.label)) }, train: { texts: V.texts.train, y: V.y.train }, vectors, runs },
  extraction,
  gsm8k: { source: gsm8k.source, test: gsm8k.test, examples: gsm8k.examples },
  instructions: { ollama: I.ollama, options: I.options, prompts: I.prompts, orders: I.orders, oos: { texts: I.oos.map((q) => q.text), intents: I.oos.map((q) => q.intent) }, runs: iruns },
};
writeFileSync(resolve(DATA, "lesson.json"), JSON.stringify(out));
console.log(`wrote lesson.json: ${Object.keys(T.models).length} templates, ${test.length} test queries, ${(JSON.stringify(out).length / 1024).toFixed(0)} KiB`);
