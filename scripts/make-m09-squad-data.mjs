#!/usr/bin/env node
// Builds Module 09's search corpus and queries from SQuAD 2.0 dev (Rajpurkar, Jia & Liang 2018,
// https://arxiv.org/abs/1806.03822; CC BY-SA 4.0, https://rajpurkar.github.io/SQuAD-explorer/).
// 10 whole Wikipedia articles (seeded draw of the 35 dev articles) are the corpus: every paragraph is a document.
// From those articles: 500 answerable questions and 100 written to have no answer, drawn with a seeded shuffle before
// any retriever was run. Each answerable question keeps its gold paragraph and every crowd answer with its character
// offset, so a chunk of any size can be judged: it is a hit when it holds a whole answer span of the gold paragraph.
// Unanswerable questions keep the paragraph they were written against (the "plausible" answers are dropped).
//   node scripts/make-m09-squad-data.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json";
const cache = resolve(ROOT, ".cache/squad2");
mkdirSync(cache, { recursive: true });
const file = resolve(cache, "dev-v2.0.json");
if (!existsSync(file)) {
  const res = await fetch(URL);
  if (!res.ok) throw new Error(`dev-v2.0.json: HTTP ${res.status}`);
  writeFileSync(file, Buffer.from(await res.arrayBuffer()));
}
const articles = JSON.parse(readFileSync(file, "utf8")).data;

/** mulberry32, so the draw is the same everywhere (as Modules 06 and 08's data scripts). */
function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffled(xs, seed) {
  const a = [...xs];
  const r = rng(seed);
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

const N_ARTICLES = 10, N_ANSWERABLE = 500, N_UNANSWERABLE = 100;
// Keep the draw in dev-file order, so document ids read in the order the articles appear in SQuAD.
const chosen = new Set(shuffled(articles.map((a) => a.title), 9).slice(0, N_ARTICLES));

const docs = [], answerable = [], unanswerable = [];
for (const a of articles) {
  if (!chosen.has(a.title)) continue;
  const title = a.title.replace(/_/g, " ");
  a.paragraphs.forEach((p, pi) => {
    const id = `${docs.length}`;
    docs.push({ id, title, para: pi, text: p.context });
    for (const q of p.qas) {
      if (q.is_impossible) { unanswerable.push({ qid: q.id, question: q.question.trim(), doc: id }); continue; }
      // Distinct answers by (start, text): crowd workers often marked the same span.
      const seen = new Set(), answers = [];
      for (const x of q.answers) {
        const key = `${x.answer_start}|${x.text}`;
        if (seen.has(key)) continue;
        seen.add(key);
        if (p.context.slice(x.answer_start, x.answer_start + x.text.length) !== x.text) throw new Error(`offset mismatch in ${q.id}`);
        answers.push({ start: x.answer_start, text: x.text });
      }
      answerable.push({ qid: q.id, question: q.question.trim(), doc: id, answers });
    }
  });
}
const queries = shuffled(answerable, 99).slice(0, N_ANSWERABLE);
const noAnswer = shuffled(unanswerable, 999).slice(0, N_UNANSWERABLE);

const out = {
  source: "SQuAD 2.0 dev (Rajpurkar, Jia & Liang 2018), CC BY-SA 4.0, https://rajpurkar.github.io/SQuAD-explorer/. Paragraph texts are from English Wikipedia (CC BY-SA); questions and answers by SQuAD's crowd workers.",
  licence: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). This file is a subset, unchanged apart from dropping SQuAD's plausible answers and duplicate answers.",
  totals: { articles: articles.length, inArticles: { answerable: answerable.length, unanswerable: unanswerable.length } },
  articles: [...new Set(docs.map((d) => d.title))],
  docs,
  queries,
  noAnswer,
};
const dir = resolve(ROOT, "src/subjects/09-semantic-search-rag/data");
mkdirSync(dir, { recursive: true });
writeFileSync(resolve(dir, "squad.json"), JSON.stringify(out));
const words = docs.reduce((n, d) => n + d.text.split(/\s+/).length, 0);
console.log(`wrote squad.json: ${out.articles.length} articles, ${docs.length} paragraphs (${words} words), ${queries.length} answerable + ${noAnswer.length} unanswerable questions (of ${answerable.length} + ${unanswerable.length} in these articles)`);
console.log(out.articles.join(", "));
