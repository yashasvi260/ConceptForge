#!/usr/bin/env node
// Derives Module 06's single lesson file (labs, worked examples and exercises) from the raw recordings. Selects and
// rearranges only: no number is edited.
//   node scripts/make-m06-lesson-data.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
const DATA = resolve(import.meta.dirname, "../src/subjects/06-text-classification/data");
const read = (f) => JSON.parse(readFileSync(resolve(DATA, f), "utf8"));
const B = read("banking.json"), E = read("encoders.json"), L = read("llm.json");
const ids = B.labels.map((l) => l.id);
const LET = "ABCDEFGHIJ";
const arg = (r) => r.indexOf(Math.max(...r));
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2; };
const out = { source: B.source, totals: B.totals, dropped_in_test: B.dropped_in_test, labels: B.labels, texts: {}, y: {}, versions: E.versions, ollama: L.ollama };
for (const s of ["train", "val", "test"]) {
  const q = B.queries.filter((x) => x.split === s);
  out.y[s] = q.map((x) => ids.indexOf(x.label));
  out.texts[s] = q.map((x) => x.text);
}
out.vectors = E.vectors;
out.label_vectors = E.label_vectors;
const pack = (e) => ({ params: e.params, dim: e.dim, head_params: e.head_params, sweep: e.sweep, best: e.best, ms: e.ms, centroid: e.centroid });
out.minilm = { ...pack(E.minilm), val_probs: E.minilm.val_probs, test_probs: E.minilm.test_probs };
out.mpnet = { ...pack(E.mpnet), test_probs: E.mpnet.test_probs.map((r) => Math.max(...r)), pred: E.mpnet.test_probs.map(arg) };
out.tfidf = { features: E.tfidf.features, sweep: E.tfidf.sweep, best: E.tfidf.best, ms: E.tfidf.ms, pred: E.tfidf.test_probs.map(arg) };
out.bert = { ...E.task_specific, test_probs: undefined, pred: E.task_specific.test_probs.map(arg) };
out.zero_shot = Object.fromEntries(["minilm", "mpnet"].map((m) => [m, Object.fromEntries(Object.entries(E[m].zero_shot).map(([k, v]) => [k, { texts: v.texts, val: v.val, test: v.test, pred: v.test_sims.map(arg) }]))]));
out.nli = E.nli;
out.flan = { small: E.flan_small, base: E.flan_base };
out.majority = E.majority;
out.budget = E.budget;
out.prompts = L.prompts;
out.llm = {};
for (const [m, r] of Object.entries(L.models)) {
  out.llm[m] = {};
  for (const [k, items] of Object.entries(r.runs)) {
    const letters = k.startsWith("letters") || k.startsWith("fewshot");
    out.llm[m][k] = {
      out: items.map((i) => i.out),
      first: letters ? undefined : items.map((i) => i.first),
      pred: items.map((i) => (letters ? (/^[A-J]\.?$/.test(i.out) ? LET.indexOf(i.out[0]) : -1) : ids.indexOf(i.out.toLowerCase()))),
      // null = the letter was not among the 20 recorded alternatives
      lp: k.startsWith("letters") ? items.map((i) => i.lp) : undefined,
      p_answer: letters ? undefined : items.map((i) => Math.round(Math.exp(i.total_lp) * 1e4) / 1e4),
      ms: median(items.map((i) => i.ms)),
      prompt_tokens: median(items.map((i) => i.pt)),
      output_tokens: median(items.map((i) => i.et)),
    };
  }
}
const json = JSON.stringify(out);
writeFileSync(resolve(DATA, "m06.json"), json);
console.log(`wrote m06.json: ${(json.length / 1024).toFixed(0)} KB`);
