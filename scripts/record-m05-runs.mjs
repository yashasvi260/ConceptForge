#!/usr/bin/env node
// Runs scripts/record-m05-runs.py in python:3.12-slim with the same pinned torch as the
// "Run it locally" captures, and writes real training runs of a tiny character-level GPT to Module 05's data folder.
//   node scripts/record-m05-runs.mjs            (about 10 minutes on 4 CPU threads)
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const TORCH = "2.15.0";
const cache = resolve(ROOT, ".cache/hf");
mkdirSync(cache, { recursive: true });
const script = [
  "set -e",
  `pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==${TORCH} >/dev/null`,
  `python -W ignore /scripts/record-m05-runs.py ${process.argv.slice(2).join(" ")} 2>/dev/null`,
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
const file = resolve(dir, "runs.json");
// With group names (node scripts/record-m05-runs.mjs overfit batch), only those groups are re-recorded and merged in.
if (process.argv.length > 2 && existsSync(file)) {
  const old = JSON.parse(readFileSync(file, "utf8"));
  data.groups = { ...old.groups, ...data.groups };
}
writeFileSync(file, JSON.stringify(data));
console.log(`wrote runs.json: ${Object.keys(data.groups).join(", ")} (torch ${data.torch}, model ${data.model.params} params)`);
