#!/usr/bin/env node
// Builds Module 08's reasoning set from GSM8K (Cobbe et al. 2021, https://arxiv.org/abs/2110.14168; MIT licence):
// 200 test problems (file order after a seeded shuffle, chosen before any model was run) and 8 training problems with
// their worked solutions, to serve as few-shot chain-of-thought examples. Each problem keeps its numeric final answer
// (the number after "####"). The classification lessons reuse Module 06's BANKING77 set (scripts/make-m06-banking-data.mjs).
//   node scripts/make-m08-gsm8k-data.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const BASE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data";
const cache = resolve(ROOT, ".cache/gsm8k");
mkdirSync(cache, { recursive: true });
for (const f of ["train.jsonl", "test.jsonl"]) {
  if (existsSync(resolve(cache, f))) continue;
  const res = await fetch(`${BASE}/${f}`);
  if (!res.ok) throw new Error(`${f}: HTTP ${res.status}`);
  writeFileSync(resolve(cache, f), Buffer.from(await res.arrayBuffer()));
}
const read = (f) => readFileSync(resolve(cache, f), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));

/** The number after "####", without thousands separators. */
function finalAnswer(solution) {
  const m = solution.match(/####\s*(-?[\d,]*\.?\d+)\s*$/);
  if (!m) throw new Error(`no final answer in: ${solution.slice(-80)}`);
  return Number(m[1].replace(/,/g, ""));
}
/** GSM8K solutions mark calculator calls as <<48/2=24>>; the readable solution drops them. */
const readable = (solution) => solution.replace(/<<[^>]*>>/g, "").replace(/\n####.*$/s, "").trim();

/** mulberry32, so the shuffle is the same everywhere (as Module 06's data script). */
function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffled(xs, seed) {
  const a = xs.map((x, i) => ({ ...x, index: i }));
  const r = rng(seed);
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

const test = read("test.jsonl"), train = read("train.jsonl");
const pick = (rows, n, seed) => shuffled(rows, seed).slice(0, n).map((x) => ({ index: x.index, question: x.question.trim(), solution: readable(x.answer), answer: finalAnswer(x.answer) }));
const out = {
  source: "GSM8K (Cobbe et al. 2021), MIT licence, https://github.com/openai/grade-school-math",
  totals: { train: train.length, test: test.length },
  test: pick(test, 200, 8),
  examples: pick(train, 8, 88),
};
const dir = resolve(ROOT, "src/subjects/08-prompt-engineering/data");
writeFileSync(resolve(dir, "gsm8k.json"), JSON.stringify(out));
console.log(`wrote gsm8k.json: ${out.test.length} test problems and ${out.examples.length} worked examples (of ${out.totals.test} test, ${out.totals.train} train)`);
