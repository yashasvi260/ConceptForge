#!/usr/bin/env node
// Runs scripts/record-m07-pipeline.py in python:3.12-slim with pinned packages and writes Module 07's measured results
// (embedders, k-means, dimensions, UMAP and HDBSCAN sweeps, BERTopic representations, Flan-T5 names, outliers, seeds).
//   node scripts/make-m07-banking-data.mjs && node scripts/record-m07-pipeline.mjs
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const DATA = resolve(ROOT, "src/subjects/07-clustering-topics/data");
const PINS = process.env.M07_UNPINNED
  ? "umap-learn hdbscan bertopic"
  : "umap-learn==0.6.0 hdbscan==0.8.44 bertopic==0.17.4";
// M07_IMAGE=<tag> skips the installs, for an image built once from the same two pip lines (faster reruns).
const IMAGE = process.env.M07_IMAGE ?? "python:3.12-slim";
const script = [
  "set -e",
  ...(process.env.M07_IMAGE ? ["true"] : [
  "pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 >/dev/null",
  `pip install -q --root-user-action=ignore transformers==5.22.2 sentence-transformers==6.2.0 sentencepiece==0.2.3 scikit-learn==1.7.2 protobuf ${PINS} >/dev/null`,
  ]),
  "python -W ignore /scripts/record-m07-pipeline.py",
].join("\n");
const out = execFileSync(
  "docker",
  ["run", "--rm", "--network", "host", "-v", `${resolve(ROOT, "scripts")}:/scripts:ro`, "-v", `${DATA}:/data:ro`, "-v", `${resolve(ROOT, ".cache/hf")}:/root/.cache/huggingface`,
    "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1", "-e", "TRANSFORMERS_VERBOSITY=error", "-e", "TOKENIZERS_PARALLELISM=false", "-e", "NUMBA_CACHE_DIR=/tmp/numba",
    IMAGE, "bash", "-c", script],
  { encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "inherit"] },
);
const r = JSON.parse(out);
writeFileSync(resolve(DATA, "m07.json"), JSON.stringify(r));
console.log("wrote m07.json", r.versions);
