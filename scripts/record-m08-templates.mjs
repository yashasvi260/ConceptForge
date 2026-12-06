#!/usr/bin/env node
// Runs scripts/record-m08-templates.py in Docker with pinned versions (tokenizers only: no model weights are
// downloaded) and writes src/subjects/08-prompt-engineering/data/templates.json for lesson 1.
//   node scripts/record-m08-templates.mjs && node scripts/make-m08-lesson-data.mjs
// M08_IMAGE=<image with the pins below installed> skips the pip install.
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const DATA = resolve(ROOT, "src/subjects/08-prompt-engineering/data");
const M06 = resolve(ROOT, "src/subjects/06-text-classification/data");
const IMAGE = process.env.M08_IMAGE ?? "python:3.12-slim";
const cache = resolve(ROOT, ".cache/hf");
mkdirSync(cache, { recursive: true });
const script = [
  "set -e",
  ...(process.env.M08_IMAGE ? [] : ["pip install -q --root-user-action=ignore transformers==5.22.2 tokenizers==0.23.3 jinja2==3.1.6 >/dev/null"]),
  "python -W ignore /scripts/record-m08-templates.py",
].join("\n");
const out = execFileSync(
  "docker",
  ["run", "--rm", "--network", "host", "-v", `${resolve(ROOT, "scripts")}:/scripts:ro`, "-v", `${M06}:/m06:ro`, "-v", `${cache}:/root/.cache/huggingface`,
    "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1", "-e", "TRANSFORMERS_VERBOSITY=error", "-e", "TOKENIZERS_PARALLELISM=false", IMAGE, "bash", "-c", script],
  { encoding: "utf8", maxBuffer: 1 << 26, stdio: ["ignore", "pipe", "inherit"] },
);
const r = JSON.parse(out);
writeFileSync(resolve(DATA, "templates.json"), JSON.stringify(r));
console.log("wrote templates.json", r.versions, Object.keys(r.models));
