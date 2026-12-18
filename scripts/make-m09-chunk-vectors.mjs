#!/usr/bin/env node
// Module 09 lesson 4: dense rankings for every chunking the lesson compares. Reads the chunk texts that
// scripts/make-m09-lesson-data.py writes to .cache/m09-chunks.json, embeds each chunk and each question with the
// site's all-MiniLM-L6-v2 (q8) exactly as lesson 3 did (one text at a time, 256-word-piece limit, mean pooling,
// unit length), and writes each question's top 50 chunks per chunking to .cache/m09-chunk-rankings.json.
// Then run the data script again: it scores these rankings (hits by answer position, word budgets).
//   python3 -I scripts/make-m09-lesson-data.py && node scripts/make-m09-chunk-vectors.mjs && python3 -I scripts/make-m09-lesson-data.py
import { env, pipeline } from "@huggingface/transformers";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const CACHE = resolve(import.meta.dirname, "../.cache");
const { configs, queries } = JSON.parse(readFileSync(resolve(CACHE, "m09-chunks.json"), "utf8"));
const MAX_WORD_PIECES = 256; // same constant as src/ml/embeddings.ts
const DEPTH = 50;

env.allowRemoteModels = false;
env.localModelPath = `${process.cwd()}/public/models/`;
const pipe = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { dtype: "q8" });

async function embed(text) {
  const inputs = pipe.tokenizer([text], { padding: true, truncation: true, max_length: MAX_WORD_PIECES });
  const { last_hidden_state } = await pipe.model(inputs);
  const rows = last_hidden_state.tolist()[0];
  const v = new Float64Array(rows[0].length);
  for (const r of rows) for (let j = 0; j < v.length; j++) v[j] += r[j];
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}

const Q = [];
for (const q of queries) Q.push(await embed(q));
const rankings = {};
const truncated = {};
for (const c of configs) {
  const t0 = Date.now();
  const D = [];
  let cut = 0;
  for (const t of c.texts) {
    D.push(await embed(t));
    if (pipe.tokenizer.tokenize(t).length + 2 > MAX_WORD_PIECES) cut++;
  }
  rankings[c.id] = Q.map((q) => {
    const s = D.map((d) => { let x = 0; for (let j = 0; j < d.length; j++) x += d[j] * q[j]; return x; });
    return s.map((_, i) => i).sort((a, b) => s[b] - s[a] || a - b).slice(0, DEPTH); // ties: earlier chunk first
  });
  truncated[c.id] = cut;
  console.log(c.id, D.length, "chunks,", cut, "longer than the model reads,", ((Date.now() - t0) / 1000).toFixed(0), "s");
}
writeFileSync(resolve(CACHE, "m09-chunk-rankings.json"), JSON.stringify({ model: "Xenova/all-MiniLM-L6-v2 (q8, as served by this site)", depth: DEPTH, truncated, rankings }));
console.log("wrote .cache/m09-chunk-rankings.json");
