#!/usr/bin/env node
// Runs scripts/record-m05-scaling.py in python:3.12-slim with the same pinned torch as the other Module 05
// recorders, and writes a real IsoFLOP scaling sweep of tiny character-level GPTs to Module 05's data folder.
//   node scripts/record-m05-scaling.mjs          (about 25 minutes on 4 CPU threads)
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const TORCH = "2.15.0";
const cache = resolve(ROOT, ".cache/hf");
mkdirSync(cache, { recursive: true });
// The twelve Project Gutenberg novels the sweep trains on (the same list as BOOKS in the .py), fetched once.
for (const id of [1342, 158, 161, 105, 121, 141, 1260, 768, 1400, 98, 145, 766]) {
  const file = resolve(cache, `pg${id}.txt`);
  if (existsSync(file)) continue;
  const res = await fetch(`https://gutenberg.pglaf.org/cache/epub/${id}/pg${id}.txt`, { headers: { "User-Agent": "Mozilla/5.0" } });
  if (!res.ok) throw new Error(`could not download Gutenberg #${id}: HTTP ${res.status}`);
  writeFileSync(file, Buffer.from(await res.arrayBuffer()));
}
const script = [
  "set -e",
  `pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==${TORCH} >/dev/null`,
  `python -W ignore /scripts/record-m05-scaling.py ${process.argv.slice(2).join(" ")}`,
].join("\n");
const out = execFileSync(
  "docker",
  ["run", "--rm", "--network", "host", "-v", `${resolve(ROOT, "scripts")}:/scripts:ro`, "-v", `${cache}:/root/.cache/huggingface`, "python:3.12-slim", "bash", "-c", script],
  { encoding: "utf8", maxBuffer: 1 << 26, stdio: ["ignore", "pipe", "inherit"] },
);
const data = JSON.parse(out);
const dir = resolve(ROOT, "src/subjects/05-how-models-learn/data");
mkdirSync(dir, { recursive: true });
const file = resolve(dir, "scaling.json");
// With budgets (node scripts/record-m05-scaling.mjs 3e13), only those budgets are re-recorded and merged in.
const only = process.argv.slice(2).map(Number);
if (only.length && existsSync(file)) {
  const old = JSON.parse(readFileSync(file, "utf8"));
  data.runs = [...old.runs.filter((r) => !only.includes(r.budget)), ...data.runs].sort((a, b) => a.budget - b.budget || a.params - b.params);
}
writeFileSync(file, JSON.stringify(data));
console.log(`wrote scaling.json: ${data.runs.length} runs over ${new Set(data.runs.map((r) => r.budget)).size} budgets (torch ${data.torch})`);
