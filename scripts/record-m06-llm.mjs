#!/usr/bin/env node
// Classifies Module 06's queries by prompting local Ollama models at temperature 0 and stores every answer with its
// first-token alternatives. Nothing is filtered: unparsable answers stay in the file.
//   OLLAMA_URL=http://<host>:11434 node scripts/record-m06-llm.mjs [model ...]
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const OLLAMA = (process.env.OLLAMA_URL ?? "http://localhost:11434").replace(/\/+$/, "");
const DATA = resolve(import.meta.dirname, "../src/subjects/06-text-classification/data");
const { labels, queries } = JSON.parse(readFileSync(resolve(DATA, "banking.json"), "utf8"));
const LETTERS = "ABCDEFGHIJ";
const HEAD = "You route messages from a bank's customers. Choose exactly one category for the message.\n\nCategories:\n";
const PROMPTS = {
  names: (t) => `${HEAD}${labels.map((l) => `- ${l.id}`).join("\n")}\n\nAnswer with the category name only.\n\nMessage: ${t}\nCategory:`,
  descriptions: (t) => `${HEAD}${labels.map((l) => `- ${l.id}: ${l.description}`).join("\n")}\n\nAnswer with the category name only.\n\nMessage: ${t}\nCategory:`,
  letters: (t) => `${HEAD}${labels.map((l, i) => `${LETTERS[i]}. ${l.id}: ${l.description}`).join("\n")}\n\nAnswer with the category's letter only.\n\nMessage: ${t}\nLetter:`,
};
const train = queries.filter((q) => q.split === "train");
const shots = labels.flatMap((l, i) => train.filter((q) => q.label === l.id).slice(0, 2).map((q) => `Message: ${q.text}\nLetter: ${LETTERS[i]}`));
PROMPTS.fewshot = (t) => PROMPTS.letters("").replace(/\n\nMessage: \nLetter:$/, "") + `\n\nExamples:\n${shots.join("\n")}\n\nMessage: ${t}\nLetter:`;

const out = resolve(DATA, "llm.json");
const file = existsSync(out) ? JSON.parse(readFileSync(out, "utf8")) : { models: {} };
file.ollama = (await (await fetch(`${OLLAMA}/api/version`)).json()).version;
file.prompts = Object.fromEntries(Object.entries(PROMPTS).map(([k, f]) => [k, f("{message}")]));
for (const model of process.argv.length > 2 ? process.argv.slice(2) : ["gemma4:12b", "qwen2.5-coder:1.5b"]) {
  const runs = {};
  for (const [kind, splits] of Object.entries({ names: ["test"], descriptions: ["test"], letters: ["val", "test"], fewshot: ["test"] })) {
    for (const split of splits) {
      const items = [];
      for (const q of queries.filter((x) => x.split === split)) {
        const res = await fetch(`${OLLAMA}/api/generate`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model, prompt: PROMPTS[kind](q.text), stream: false, think: false, logprobs: true, top_logprobs: 20, options: { num_ctx: 32768, temperature: 0, num_predict: 16 } }),
        });
        if (!res.ok) throw new Error(`${model} ${kind}: HTTP ${res.status} ${await res.text()}`);
        const r = await res.json();
        const top = r.logprobs?.[0]?.top_logprobs ?? [];
        items.push({
          out: r.response.trim(),
          first: r.logprobs?.[0]?.token,
          lp: kind === "letters" || kind === "fewshot"
            ? [...LETTERS].map((c) => { const h = top.find((t) => t.token.trim() === c); return h ? Math.round(h.logprob * 1e4) / 1e4 : null; })
            : top.slice(0, 5).map((t) => [t.token, Math.round(t.logprob * 1e4) / 1e4]),
          // Sum over the answer's tokens = log-probability of the whole answer.
          total_lp: Math.round((r.logprobs ?? []).reduce((a, t) => a + t.logprob, 0) * 1e4) / 1e4,
          ms: Math.round(r.total_duration / 1e6),
          pt: r.prompt_eval_count, et: r.eval_count,
        });
      }
      runs[`${kind}/${split}`] = items;
      const truth = queries.filter((x) => x.split === split).map((x) => labels.findIndex((l) => l.id === x.label));
      const pred = items.map((i) => (kind === "letters" || kind === "fewshot" ? LETTERS.indexOf(i.out.replace(/[.\s]+$/, "")) : labels.findIndex((l) => l.id === i.out.toLowerCase())));
      pred.forEach((p, i) => { if (items[i].out === "") pred[i] = -1; });
      console.log(model, kind, split, "accuracy", pred.filter((p, i) => p === truth[i]).length / truth.length, "unparsed", pred.filter((p) => p < 0).length, "e.g.", JSON.stringify(items.slice(0, 2)).slice(0, 260));
    }
  }
  file.models[model] = { recordedAt: new Date().toISOString(), runs };
  writeFileSync(out, JSON.stringify(file));
}
