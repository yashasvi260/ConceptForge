#!/usr/bin/env node
// Runs scripts/record-m05-memory.py in python:3.12-slim with the same pinned torch/transformers as the
// "Run it locally" captures, and writes real GPT-2 training-memory measurements to Module 05's data folder.
//   node scripts/record-m05-memory.mjs
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const TORCH = "2.15.0";
const TRANSFORMERS = "5.22.2";
const cache = resolve(ROOT, ".cache/hf");
mkdirSync(cache, { recursive: true });
const script = [
  "set -e",
  `pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==${TORCH} >/dev/null`,
  `pip install -q --root-user-action=ignore transformers==${TRANSFORMERS} >/dev/null`,
  "python -W ignore /scripts/record-m05-memory.py 2>/dev/null",
].join("\n");
const out = execFileSync(
  "docker",
  [
    "run", "--rm", "--network", "host",
    "-v", `${resolve(ROOT, "scripts")}:/scripts:ro`,
    "-v", `${cache}:/root/.cache/huggingface`,
    "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1", "-e", "TRANSFORMERS_VERBOSITY=error",
    "python:3.12-slim", "bash", "-c", script,
  ],
  { encoding: "utf8", maxBuffer: 1 << 26, stdio: ["ignore", "pipe", "inherit"] },
);
const data = JSON.parse(out);
const dir = resolve(ROOT, "src/subjects/05-how-models-learn/data");
mkdirSync(dir, { recursive: true });
writeFileSync(resolve(dir, "memory.json"), JSON.stringify(data));
console.log(`wrote memory.json: weights ${data.static.weights_mb} MB, Adam ${data.static.adam_mb} MB, activations ${JSON.stringify(data.activations)}`);
