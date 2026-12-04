#!/usr/bin/env node
// Derives Module 07's lesson file (labs, worked examples and exercises) from the corpus and the raw recordings.
// Selects and rearranges only: no number is edited.
//   node scripts/make-m07-banking-data.mjs && node scripts/record-m07-pipeline.mjs
//   OLLAMA_URL=... node scripts/record-generations.mjs scripts/recordings/07-topic-names.mjs
//   node scripts/make-m07-lesson-data.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
const DATA = resolve(import.meta.dirname, "../src/subjects/07-clustering-topics/data");
const read = (f) => JSON.parse(readFileSync(resolve(DATA, f), "utf8"));
const B = read("banking.json"), R = read("m07.json"), N = read("recordings/topic-names.json");
const ids = B.labels.map((l) => l.id);
const names = {};
for (const it of N.items) {
  const [, variant, t] = it.key.split(":");
  (names[t] ??= {})[variant] = it.output.trim();
}
const { vectors, layout2d, umap5, ...results } = R;
const out = {
  source: B.source, totals: B.totals, dropped_in_test: B.dropped_in_test, labels: B.labels,
  texts: B.docs.map((d) => d.text), y: B.docs.map((d) => ids.indexOf(d.label)),
  vectors, layout2d, umap5,
  ...results,
  // The held-back queries and what the recorded pipeline did with them, in one object.
  fresh: { texts: B.fresh.map((d) => d.text), y: B.fresh.map((d) => ids.indexOf(d.label)), ...R.fresh },
  silhouette_truth: R.baselines.silhouette_truth,
  names: { model: N.model, ollama: N.ollamaVersion, byTopic: names },
};
writeFileSync(resolve(DATA, "lesson.json"), JSON.stringify(out));
console.log(`wrote lesson.json: ${out.texts.length} queries, ${Object.keys(names).length} named topics, ${(JSON.stringify(out).length / 1024).toFixed(0)} KiB`);
