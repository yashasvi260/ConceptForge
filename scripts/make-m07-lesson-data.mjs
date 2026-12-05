#!/usr/bin/env node
// Derives Module 07's lesson file (labs, worked examples and exercises) from the corpus and the raw recordings.
// Selects and rearranges only: no number is edited.
//   node scripts/make-m07-banking-data.mjs && node scripts/record-m07-pipeline.mjs
//   OLLAMA_URL=... node scripts/record-generations.mjs scripts/recordings/07-topic-names.mjs
//   node scripts/record-m07-name-sims.mjs
//   node scripts/make-m07-lesson-data.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
const DATA = resolve(import.meta.dirname, "../src/subjects/07-clustering-topics/data");
const read = (f) => JSON.parse(readFileSync(resolve(DATA, f), "utf8"));
const B = read("banking.json"), R = read("m07.json"), N = read("recordings/topic-names.json");
const P = read("topicNames.json"), S = read("name-sims.json");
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
  // templates and the exact prompts sent, so the lesson 8 exercise can rebuild them
  names: { model: N.model, ollama: N.ollamaVersion, byTopic: names, templates: P, prompts: Object.fromEntries(N.items.map((it) => [it.key, it.prompt])) },
  // each topic description's cosine similarity to every intent name, by two judges (scripts/record-m07-name-sims.py)
  name_sims: { topics: S.topics, intents: S.intents, labels: S.labels, texts: S.texts, judges: S.judges },
};
writeFileSync(resolve(DATA, "lesson.json"), JSON.stringify(out));
console.log(`wrote lesson.json: ${out.texts.length} queries, ${Object.keys(names).length} named topics, ${(JSON.stringify(out).length / 1024).toFixed(0)} KiB`);
