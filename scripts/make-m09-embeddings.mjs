#!/usr/bin/env node
// Module 09 lesson 3: all-MiniLM-L6-v2 vectors for every paragraph and question of the SQuAD subset, computed
// exactly as the page embeds a typed query (src/ml/embeddings.ts): the site's own q8 model, the model card's
// 256-word-piece limit, mean pooling over real word pieces, L2 normalisation. Stored as int8 codes, one scale per vector.
//   node scripts/make-m09-embeddings.mjs
import { env, pipeline } from "@huggingface/transformers";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const DIR = resolve(import.meta.dirname, "../src/subjects/09-semantic-search-rag/data");
const squad = JSON.parse(readFileSync(resolve(DIR, "squad.json"), "utf8"));
const MAX_WORD_PIECES = 256; // same constant as src/ml/embeddings.ts

env.allowRemoteModels = false;
env.localModelPath = `${process.cwd()}/public/models/`;
const pipe = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { dtype: "q8" });

/** One text at a time, so no padding is involved: identical to the page embedding a single query. */
async function embed(text) {
  const inputs = pipe.tokenizer([text], { padding: true, truncation: true, max_length: MAX_WORD_PIECES });
  const { last_hidden_state } = await pipe.model(inputs);
  const rows = last_hidden_state.tolist()[0];
  const v = new Array(rows[0].length).fill(0);
  for (const r of rows) for (let j = 0; j < v.length; j++) v[j] += r[j];
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}

const pieces = (t) => pipe.tokenizer.tokenize(t).length + 2; // with [CLS] and [SEP]
const groups = {
  docs: squad.docs.map((d) => d.text),
  queries: squad.queries.map((q) => q.question),
  noAnswer: squad.noAnswer.map((q) => q.question),
};
const vecs = {};
for (const [k, texts] of Object.entries(groups)) {
  vecs[k] = [];
  for (const t of texts) vecs[k].push(await embed(t));
  console.log(k, vecs[k].length);
}

// One scale per vector: its largest |component| maps to 127. Cosine needs no scale at all (vectors are re-normalised
// after decoding), so only the int8 codes are stored.
const code = (v) => { const m = v.reduce((a, x) => Math.max(a, Math.abs(x)), 0) / 127; return v.map((x) => Math.round(x / m)); };
const b64 = (rows) => Buffer.from(Int8Array.from(rows.map(code).flat()).buffer).toString("base64");
const docPieces = groups.docs.map(pieces);
// How many characters of a long paragraph the model reads: the longest prefix that fits in the limit.
const readChars = groups.docs.map((t, i) => {
  if (docPieces[i] <= MAX_WORD_PIECES) return t.length;
  let lo = 0, hi = t.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (pieces(t.slice(0, mid)) <= MAX_WORD_PIECES) lo = mid; else hi = mid - 1;
  }
  return lo;
});

// Does storing int8 change any gold paragraph's rank? (Compared with the unrounded vectors.)
const deq = (v) => { const q = code(v); const n = Math.hypot(...q); return q.map((x) => x / n); };
const dot = (a, b) => a.reduce((s, x, j) => s + x * b[j], 0);
const goldRank = (qv, D, g) => { const s = D.map((d) => dot(qv, d)); return 1 + s.filter((x) => x > s[g]).length; };
const Dq = vecs.docs.map(deq);
let moved = 0;
squad.queries.forEach((q, i) => { if (goldRank(vecs.queries[i], vecs.docs, +q.doc) !== goldRank(deq(vecs.queries[i]), Dq, +q.doc)) moved++; });
console.log(`int8 storage moves the gold rank of ${moved} of ${squad.queries.length} questions`);
const out = {
  model: "Xenova/all-MiniLM-L6-v2 (q8, as served by this site)",
  maxWordPieces: MAX_WORD_PIECES,
  dim: vecs.docs[0].length,
  docPieces,
  readChars,
  int8GoldRankChanges: moved,
  docs: b64(vecs.docs),
  queries: b64(vecs.queries),
  noAnswer: b64(vecs.noAnswer),
};
writeFileSync(resolve(DIR, "embeddings.json"), JSON.stringify(out));
const trunc = docPieces.filter((p) => p > MAX_WORD_PIECES).length;
console.log(`dim ${out.dim}, truncated paragraphs ${trunc} of ${docPieces.length},`,
  `max pieces ${docPieces.reduce((a, b) => Math.max(a, b))}, ${(JSON.stringify(out).length / 1024).toFixed(0)} KiB`);
