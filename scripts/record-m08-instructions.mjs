#!/usr/bin/env node
// Records Module 08 lesson 2 (instructions): Module 06's 400 BANKING77 test queries classified by local Ollama models
// at temperature 0 under prompts that each change one thing (how specific, label order, where the message sits, a
// "none" guard), plus 201 out-of-scope queries (3 from each of the 67 intents Module 06 left out) for the guard.
// Every answer is stored as returned: nothing is parsed, filtered or retried.
//   node scripts/make-m06-banking-data.mjs   (fills .cache/banking77)
//   OLLAMA_URL=http://<host>:11434 node scripts/record-m08-instructions.mjs [model ...]
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const OLLAMA = (process.env.OLLAMA_URL ?? "http://localhost:11434").replace(/\/+$/, "");
const DATA = resolve(ROOT, "src/subjects/08-prompt-engineering/data");
const M06 = resolve(ROOT, "src/subjects/06-text-classification/data");
const { labels, queries } = JSON.parse(readFileSync(resolve(M06, "banking.json"), "utf8"));
const test = queries.filter((q) => q.split === "test");

/** RFC 4180 CSV, as scripts/make-m06-banking-data.mjs. */
function parseCsv(s) {
  const rows = [];
  let row = [], cell = "", q = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) {
      if (c === '"' && s[i + 1] === '"') (cell += '"'), i++;
      else if (c === '"') q = false;
      else cell += c;
    } else if (c === '"') q = true;
    else if (c === ",") row.push(cell), (cell = "");
    else if (c === "\n") row.push(cell.replace(/\r$/, "")), rows.push(row), (row = []), (cell = "");
    else cell += c;
  }
  if (cell || row.length) row.push(cell), rows.push(row);
  return rows.slice(1).map(([text, label]) => ({ text: text.replace(/\s+/g, " ").trim(), label: label.trim() }));
}
/** mulberry32, so shuffles are the same everywhere. */
function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffled(n, seed) {
  const a = [...Array(n).keys()], r = rng(seed);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

// Out of scope: the official test split's queries of the 67 other intents, 3 per intent (file order after a seeded
// shuffle, intents in file order).
const csv = parseCsv(readFileSync(resolve(ROOT, ".cache/banking77/test.csv"), "utf8"));
const SOURCE = ["card_arrival", "card_delivery_estimate", "lost_or_stolen_card", "compromised_card", "card_payment_not_recognised",
  "declined_card_payment", "card_not_working", "pending_card_payment", "transfer_not_received_by_recipient", "pending_transfer"];
const others = [...new Set(csv.map((r) => r.label))].filter((l) => !SOURCE.includes(l));
if (others.length !== 67) throw new Error(`${others.length} other intents`);
const oos = others.flatMap((intent, k) => {
  const pool = csv.filter((r) => r.label === intent);
  return shuffled(pool.length, 100 + k).slice(0, 3).map((i) => ({ text: pool[i].text, intent }));
});

const ORDERS = { original: [...labels.keys()], reversed: [...labels.keys()].reverse(), shuffle1: shuffled(10, 1), shuffle2: shuffled(10, 2), shuffle3: shuffled(10, 3) };
const HEAD = "You route messages from a bank's customers. Choose exactly one category for the message.\n\nCategories:\n";
const list = (order) => order.map((i) => `- ${labels[i].id}: ${labels[i].description}`).join("\n");
const ANSWER = "\n\nAnswer with the category name only.";
const PROMPTS = {
  // what people write first: a task and the label names, nothing about the answer
  bare: (t) => `Classify this bank customer's message into one of these categories: ${labels.map((l) => l.id).join(", ")}.\n\n${t}`,
  // Module 06's two prompts, character for character
  names: (t) => `${HEAD}${labels.map((l) => `- ${l.id}`).join("\n")}${ANSWER}\n\nMessage: ${t}\nCategory:`,
  descriptions: (t) => `${HEAD}${list(ORDERS.original)}${ANSWER}\n\nMessage: ${t}\nCategory:`,
  ...Object.fromEntries(["reversed", "shuffle1", "shuffle2", "shuffle3"].map((o) => [o, (t) => `${HEAD}${list(ORDERS[o])}${ANSWER}\n\nMessage: ${t}\nCategory:`])),
  // the same words with the message first
  "message-first": (t) => `Message: ${t}\n\n${HEAD}${list(ORDERS.original)}${ANSWER}\nCategory:`,
  // a way out for messages that fit nothing
  guard: (t) => `${HEAD}${list(ORDERS.original)}\n\nIf the message fits none of the categories, answer none.${ANSWER}\n\nMessage: ${t}\nCategory:`,
};
const RUNS = [...Object.keys(PROMPTS).map((k) => [k, "test"]), ["descriptions", "oos"], ["guard", "oos"]];

const out = resolve(DATA, "instructions.json");
const file = existsSync(out) ? JSON.parse(readFileSync(out, "utf8")) : { models: {} };
file.ollama = (await (await fetch(`${OLLAMA}/api/version`)).json()).version;
file.options = { num_ctx: 32768, temperature: 0, num_predict: 96 };
file.prompts = Object.fromEntries(Object.entries(PROMPTS).map(([k, f]) => [k, f("{message}")]));
file.orders = ORDERS;
file.oos = oos;
for (const model of process.argv.length > 2 ? process.argv.slice(2) : ["gemma4:12b", "qwen2.5-coder:1.5b"]) {
  const runs = {};
  for (const [kind, split] of RUNS) {
    const items = [];
    for (const { text } of split === "test" ? test : oos) {
      const res = await fetch(`${OLLAMA}/api/generate`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model, prompt: PROMPTS[kind](text), stream: false, think: false, options: file.options }),
      });
      if (!res.ok) throw new Error(`${model} ${kind}: HTTP ${res.status} ${await res.text()}`);
      const r = await res.json();
      items.push({ out: r.response, pt: r.prompt_eval_count, et: r.eval_count, ms: Math.round(r.total_duration / 1e6) });
    }
    runs[`${kind}/${split}`] = items;
    const exact = items.filter((x, i) => split === "test" && x.out.trim().toLowerCase() === test[i].label).length;
    console.log(model, kind, split, "exact-match", exact, "e.g.", JSON.stringify(items.slice(0, 2).map((x) => x.out)).slice(0, 160));
  }
  file.models[model] = { recordedAt: new Date().toISOString(), runs };
  writeFileSync(out, JSON.stringify(file));
}
