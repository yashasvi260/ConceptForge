#!/usr/bin/env node
// Writes the text for Module 05's recap mini-project (a character model trained in the browser with NumPy):
// the first 200,000 characters of Pride and Prejudice to train on and 20,000 characters from the held-out last 10%
// of the book to validate on, whitespace normalised exactly like scripts/record-m05-runs.py.
//   node scripts/record-m05-recap.mjs
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const cache = resolve(ROOT, ".cache/hf");
const file = resolve(cache, "pg1342.txt");
if (!existsSync(file)) {
  mkdirSync(cache, { recursive: true });
  const res = await fetch("https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt", { headers: { "User-Agent": "Mozilla/5.0" } });
  if (!res.ok) throw new Error(`could not download Pride and Prejudice: HTTP ${res.status}`);
  writeFileSync(file, Buffer.from(await res.arrayBuffer()));
}
const raw = readFileSync(file, "utf8");
const start = raw.indexOf("It is a truth universally acknowledged");
const end = raw.indexOf("*** END OF THE PROJECT GUTENBERG EBOOK");
const book = raw.slice(start, end).split(/\s+/).filter(Boolean).join(" ");
const heldOut = Math.floor(0.9 * book.length); // the same 90/10 split as the tiny-GPT runs
const train = book.slice(0, 200_000);
const val = book.slice(heldOut, heldOut + 20_000);
const out = {
  source: "Pride and Prejudice (Project Gutenberg #1342), whitespace normalised",
  book_chars: book.length,
  train,
  val,
  val_starts_at: heldOut,
};
writeFileSync(resolve(ROOT, "src/subjects/05-how-models-learn/data/recap.json"), JSON.stringify(out));
console.log(`wrote recap.json: ${train.length} training and ${val.length} validation characters of ${book.length}`);
