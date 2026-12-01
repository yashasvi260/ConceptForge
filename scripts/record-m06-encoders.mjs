#!/usr/bin/env node
// Runs scripts/record-m06-encoders.py in python:3.12-slim with pinned packages and writes Module 06's measured results
// for every CPU method (baselines, heads, task-specific BERT, NLI and embedding zero-shot, Flan-T5).
//   node scripts/make-m06-banking-data.mjs && node scripts/record-m06-encoders.mjs
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const DATA = resolve(ROOT, "src/subjects/06-text-classification/data");
const script = [
  "set -e",
  "pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 >/dev/null",
  "pip install -q --root-user-action=ignore transformers==5.22.2 sentence-transformers==6.2.0 sentencepiece==0.2.3 scikit-learn==1.7.2 protobuf tiktoken >/dev/null",
  "python -W ignore /scripts/record-m06-encoders.py",
].join("\n");
const out = execFileSync(
  "docker",
  ["run", "--rm", "--network", "host", "-v", `${resolve(ROOT, "scripts")}:/scripts:ro`, "-v", `${DATA}:/data:ro`, "-v", `${resolve(ROOT, ".cache/hf")}:/root/.cache/huggingface`,
    "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1", "-e", "TRANSFORMERS_VERBOSITY=error", "-e", "TOKENIZERS_PARALLELISM=false", "python:3.12-slim", "bash", "-c", script],
  { encoding: "utf8", maxBuffer: 1 << 27, stdio: ["ignore", "pipe", "inherit"] },
);
const r = JSON.parse(out);
writeFileSync(resolve(DATA, "encoders.json"), JSON.stringify(r));
console.log("wrote encoders.json", r.versions);
