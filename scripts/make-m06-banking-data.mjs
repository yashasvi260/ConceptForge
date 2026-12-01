#!/usr/bin/env node
// Builds Module 06's dataset from BANKING77 (Casanueva et al. 2020, https://arxiv.org/abs/2003.04807; CC BY 4.0).
// Ten intents in confusable pairs, chosen before any model was run. Per intent: the first 40 training queries and the
// next 20 as validation (file order after a seeded shuffle), and all 40 queries of the official test split.
// Training queries whose normalised text also appears in the test split are dropped first.
//   node scripts/make-m06-banking-data.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data";
const cache = resolve(ROOT, ".cache/banking77");
mkdirSync(cache, { recursive: true });
for (const f of ["train.csv", "test.csv"]) {
  if (existsSync(resolve(cache, f))) continue;
  const res = await fetch(`${BASE}/${f}`);
  if (!res.ok) throw new Error(`${f}: HTTP ${res.status}`);
  writeFileSync(resolve(cache, f), Buffer.from(await res.arrayBuffer()));
}

/** RFC 4180 CSV (quoted fields may hold commas, quotes and newlines). */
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
/** mulberry32, so the shuffle is the same everywhere. */
function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// Short names and one-sentence descriptions written for this lesson, before any result was seen.
const LABELS = [
  ["card_arrival", "arrival", "A card the customer ordered has not arrived yet."],
  ["card_delivery_estimate", "delivery_time", "How long card delivery takes, or choosing a delivery date."],
  ["lost_or_stolen_card", "lost_card", "The customer's card was lost or stolen."],
  ["compromised_card", "compromised", "Someone else may be using the customer's card or card details."],
  ["card_payment_not_recognised", "unknown_payment", "A card payment on the statement that the customer does not recognise."],
  ["declined_card_payment", "declined", "A card payment was declined."],
  ["card_not_working", "not_working", "The customer's card does not work or is broken."],
  ["pending_card_payment", "pending_payment", "A card payment still shows as pending."],
  ["transfer_not_received_by_recipient", "not_received", "A transfer was sent but the recipient has not received it."],
  ["pending_transfer", "pending_transfer", "A bank transfer is still pending or processing."],
];
const norm = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const train = parseCsv(readFileSync(resolve(cache, "train.csv"), "utf8"));
const test = parseCsv(readFileSync(resolve(cache, "test.csv"), "utf8"));
const testTexts = new Set(test.map((r) => norm(r.text)));
const rows = [];
let leaked = 0;
for (const [src, id] of LABELS) {
  const pool = train.filter((r) => r.label === src && (!testTexts.has(norm(r.text)) || (leaked++, false)));
  const seen = new Set();
  const uniq = pool.filter((r) => !seen.has(norm(r.text)) && seen.add(norm(r.text)));
  const r = rng(6);
  for (let i = uniq.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [uniq[i], uniq[j]] = [uniq[j], uniq[i]]; }
  if (uniq.length < 60) throw new Error(`${src}: only ${uniq.length} unique training queries`);
  uniq.slice(0, 40).forEach((x) => rows.push({ text: x.text, label: id, split: "train" }));
  uniq.slice(40, 60).forEach((x) => rows.push({ text: x.text, label: id, split: "val" }));
  const t = test.filter((x) => x.label === src);
  if (t.length !== 40) throw new Error(`${src}: ${t.length} test queries`);
  t.forEach((x) => rows.push({ text: x.text, label: id, split: "test" }));
}
const order = { train: 0, val: 1, test: 2 };
rows.sort((a, b) => order[a.split] - order[b.split]);
const out = {
  source: "BANKING77 (Casanueva et al. 2020), CC BY 4.0, https://github.com/PolyAI-LDN/task-specific-datasets",
  totals: { train: train.length, test: test.length, intents: new Set(train.map((r) => r.label)).size },
  dropped_in_test: leaked,
  labels: LABELS.map(([source, id, description]) => ({ id, source, description })),
  queries: rows,
};
const dir = resolve(ROOT, "src/subjects/06-text-classification/data");
writeFileSync(resolve(dir, "banking.json"), JSON.stringify(out));
const n = (s) => rows.filter((r) => r.split === s).length;
console.log(`wrote banking.json: ${n("train")} train, ${n("val")} val, ${n("test")} test; dropped ${leaked} training queries that were in the test split; totals ${JSON.stringify(out.totals)}`);
