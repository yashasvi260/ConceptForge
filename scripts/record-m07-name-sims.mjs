#!/usr/bin/env node
// Runs scripts/record-m07-name-sims.py in Docker (same pins as record-m07-pipeline.mjs) and writes
// data/name-sims.json: each topic description's cosine similarity to every intent name, for lesson 8.
//   node scripts/record-m07-pipeline.mjs && OLLAMA_URL=... node scripts/record-generations.mjs scripts/recordings/07-topic-names.mjs
//   node scripts/record-m07-name-sims.mjs && node scripts/make-m07-lesson-data.mjs
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const DATA = resolve(ROOT, "src/subjects/07-clustering-topics/data");
const IMAGE = process.env.M07_IMAGE ?? "python:3.12-slim";
const script = [
  "set -e",
  ...(process.env.M07_IMAGE ? [] : [
    "pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 >/dev/null",
    "pip install -q --root-user-action=ignore transformers==5.22.2 sentence-transformers==6.2.0 >/dev/null",
  ]),
  "python -W ignore /scripts/record-m07-name-sims.py",
].join("\n");
const out = execFileSync(
  "docker",
  ["run", "--rm", "--network", "host", "-v", `${resolve(ROOT, "scripts")}:/scripts:ro`, "-v", `${DATA}:/data:ro`, "-v", `${resolve(ROOT, ".cache/hf")}:/root/.cache/huggingface`,
    "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1", "-e", "TRANSFORMERS_VERBOSITY=error", "-e", "TOKENIZERS_PARALLELISM=false", IMAGE, "bash", "-c", script],
  { encoding: "utf8", maxBuffer: 1 << 26, stdio: ["ignore", "pipe", "inherit"] },
);
const r = JSON.parse(out);
writeFileSync(resolve(DATA, "name-sims.json"), JSON.stringify(r));
console.log("wrote name-sims.json", Object.keys(r.judges), r.versions);
