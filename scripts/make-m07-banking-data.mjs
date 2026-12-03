#!/usr/bin/env node
// Builds Module 07's corpus from BANKING77 (Casanueva et al. 2020, https://arxiv.org/abs/2003.04807; CC BY 4.0).
// Eighteen intents, chosen before any model was run: confusable pairs inside five broad themes (card delivery,
// access and security, exchange rates, cash, top-ups) plus six intents that stand alone, so there is structure at
// two granularities. The pipeline never sees the labels; lessons use them only to score a clustering.
// Per intent: 30 training queries form the corpus (after dropping texts that also appear in the test split and
// duplicates, seeded shuffle), and the first 10 test queries are "new" queries arriving after the topic model is fitted.
//   node scripts/make-m07-banking-data.mjs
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
// [BANKING77 intent, our id, broad theme]. Short ids written for this lesson, before any result was seen.
const LABELS = [
  ["card_arrival", "card_arrival", "card delivery"],
  ["card_delivery_estimate", "delivery_time", "card delivery"],
  ["lost_or_stolen_phone", "lost_phone", "access and security"],
  ["passcode_forgotten", "forgot_passcode", "access and security"],
  ["pin_blocked", "pin_blocked", "access and security"],
  ["change_pin", "change_pin", "access and security"],
  ["exchange_rate", "exchange_rate", "exchange rates"],
  ["card_payment_wrong_exchange_rate", "wrong_rate", "exchange rates"],
  ["cash_withdrawal_charge", "atm_fee", "cash"],
  ["declined_cash_withdrawal", "atm_declined", "cash"],
  ["top_up_failed", "top_up_failed", "top-ups"],
  ["top_up_limits", "top_up_limits", "top-ups"],
  ["apple_pay_or_google_pay", "mobile_wallet", "stands alone"],
  ["age_limit", "age_limit", "stands alone"],
  ["terminate_account", "close_account", "stands alone"],
  ["verify_my_identity", "verify_identity", "stands alone"],
  ["transaction_charged_twice", "charged_twice", "stands alone"],
  ["Refund_not_showing_up", "refund_missing", "stands alone"],
];
const PER_INTENT = 30, NEW_PER_INTENT = 10;
const norm = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const train = parseCsv(readFileSync(resolve(cache, "train.csv"), "utf8"));
const test = parseCsv(readFileSync(resolve(cache, "test.csv"), "utf8"));
const testTexts = new Set(test.map((r) => norm(r.text)));
const docs = [], fresh = [];
let leaked = 0;
for (const [src, id] of LABELS) {
  const pool = train.filter((r) => r.label === src && (!testTexts.has(norm(r.text)) || (leaked++, false)));
  const seen = new Set();
  const uniq = pool.filter((r) => !seen.has(norm(r.text)) && seen.add(norm(r.text)));
  const r = rng(7);
  for (let i = uniq.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [uniq[i], uniq[j]] = [uniq[j], uniq[i]]; }
  if (uniq.length < PER_INTENT) throw new Error(`${src}: only ${uniq.length} unique training queries`);
  uniq.slice(0, PER_INTENT).forEach((x) => docs.push({ text: x.text, label: id }));
  const t = test.filter((x) => x.label === src);
  if (t.length < NEW_PER_INTENT) throw new Error(`${src}: ${t.length} test queries`);
  t.slice(0, NEW_PER_INTENT).forEach((x) => fresh.push({ text: x.text, label: id }));
}
// Interleave the corpus with a seeded shuffle, so nothing downstream can lean on file order.
const r = rng(70);
for (let i = docs.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [docs[i], docs[j]] = [docs[j], docs[i]]; }
const out = {
  source: "BANKING77 (Casanueva et al. 2020), CC BY 4.0, https://github.com/PolyAI-LDN/task-specific-datasets",
  totals: { train: train.length, test: test.length, intents: new Set(train.map((r) => r.label)).size },
  dropped_in_test: leaked,
  labels: LABELS.map(([source, id, theme]) => ({ id, source, theme })),
  docs: docs.map((d, i) => ({ id: `d${String(i).padStart(3, "0")}`, ...d })),
  fresh: fresh.map((d, i) => ({ id: `n${String(i).padStart(3, "0")}`, ...d })),
};
const dir = resolve(ROOT, "src/subjects/07-clustering-topics/data");
writeFileSync(resolve(dir, "banking.json"), JSON.stringify(out));
console.log(`wrote banking.json: ${docs.length} corpus queries, ${fresh.length} new queries, ${LABELS.length} intents; dropped ${leaked} training queries that were in the test split`);
