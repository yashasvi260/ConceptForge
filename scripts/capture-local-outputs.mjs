#!/usr/bin/env node
// Runs a module's "Run it locally" listings in a clean python:3.12-slim container with pinned packages and
// saves their real output next to the code, so the page never shows an output nobody ran.
//   OLLAMA_URL=http://<host>:11434 node scripts/capture-local-outputs.mjs [--module 02] [id ...]
// Needs Docker; repgen and gemma-letters also need Ollama with gemma4:12b. Hugging Face models are cached in .cache/hf.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const IMAGE = "python:3.12-slim";
/** Exact versions; the page shows this same install line. */
const BASE = { torch: "2.15.0", transformers: "5.22.2", "sentence-transformers": "6.2.0", sentencepiece: "0.2.3" };
const MODULES = {
  "01": { dir: "src/subjects/01-intro-llms/deep", packages: BASE, ids: ["dense", "context", "encdec", "repgen"] },
  "03": { dir: "src/subjects/03-transformer-internals/deep", packages: BASE, ids: ["gpt2-block"] },
  "04": { dir: "src/subjects/04-generation-inference/deep", packages: BASE, ids: ["gpt2-generate"] },
  "05": { dir: "src/subjects/05-how-models-learn/deep", packages: { torch: BASE.torch, transformers: BASE.transformers }, ids: ["hf-loss", "autograd-check", "sgd-momentum", "adamw-check", "grad-accum", "training-memory", "count-flops", "char-mlp"] },
  "06": {
    dir: "src/subjects/06-text-classification/deep",
    packages: { ...BASE, "scikit-learn": "1.7.2" },
    ids: ["sk-report", "ready-made", "embed-head", "nli-zero-shot", "gemma-letters"],
  },
  "07": {
    dir: "src/subjects/07-clustering-topics/deep",
    packages: { ...BASE, "scikit-learn": "1.7.2", "umap-learn": "0.6.0", hdbscan: "0.8.44", bertopic: "0.17.4" },
    ids: ["cluster-scores", "embed-compare", "kmeans-k", "reduce-spaces", "umap-sweep", "hdbscan-size", "topic-words", "recap-swap"],
  },
  "08": {
    dir: "src/subjects/08-prompt-engineering/deep",
    // tokenizers only: no torch needed
    packages: { transformers: BASE.transformers, jinja2: "3.1.6" },
    ids: ["chat-templates"],
  },
  "09": {
    dir: "src/subjects/09-semantic-search-rag/deep",
    // pure-Python ranking scored by ranx (numba); bm25s (numpy, scipy); sentence-transformers (torch) for dense-squad;
    // faiss-cpu (wheels for Python 3.12; hnswlib would need a compiler in the slim image) for index-squad
    packages: { ranx: "0.3.21", bm25s: "0.2.14", torch: BASE.torch, "sentence-transformers": BASE["sentence-transformers"], "faiss-cpu": "1.16.1" },
    ids: ["overlap-ranx", "bm25s-squad", "dense-squad", "chunk-squad", "index-squad", "hybrid-squad"],
  },
  "02": {
    dir: "src/subjects/02-tokens-embeddings/deep",
    packages: { ...BASE, tokenizers: "0.23.3", tiktoken: "0.14.0" },
    ids: ["train-bpe", "compare-tokenizers", "tiktoken-counts", "sentence-search"],
  },
};
const args = process.argv.slice(2);
const mi = args.indexOf("--module");
const mod = MODULES[mi >= 0 ? args[mi + 1] : "01"];
if (!mod) throw new Error(`unknown module; known: ${Object.keys(MODULES).join(", ")}`);
const DIR = `${mod.dir}/local`;
const OUT = `${mod.dir}/local-outputs.json`;
export const PACKAGES = mod.packages;
const IDS = mod.ids;

const only = args.filter((a, i) => i !== mi && i !== mi + 1);
const ids = only.length ? only : IDS;
const ollama = process.env.OLLAMA_URL;
if (ids.some((i) => i === "repgen" || i === "gemma-letters") && !ollama) throw new Error("set OLLAMA_URL (e.g. http://172.30.208.1:11434) to capture repgen or gemma-letters");

const cache = resolve(ROOT, ".cache/hf");
mkdirSync(cache, { recursive: true });
const out = existsSync(resolve(ROOT, OUT)) ? JSON.parse(readFileSync(resolve(ROOT, OUT), "utf8")) : {};

const pins = Object.entries(PACKAGES).map(([p, v]) => `${p}==${v}`).join(" ");
const script = [
  "set -e",
  // CPU wheels keep the download small; outputs are the same on any CPU.
  ...(PACKAGES.torch ? [`pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==${PACKAGES.torch} >/dev/null`] : []),
  `pip install -q --root-user-action=ignore ${pins} >/dev/null`,
  ...ids.map((id) => `echo "@@@ ${id}"; python -W ignore /listings/${id}.py 2>/dev/null`),
].join("\n");

const stdout = execFileSync(
  "docker",
  [
    "run", "--rm", "--network", "host",
    "-v", `${resolve(ROOT, DIR)}:/listings:ro`,
    "-v", `${cache}:/root/.cache/huggingface`,
    "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1", "-e", "TRANSFORMERS_VERBOSITY=error", "-e", "TOKENIZERS_PARALLELISM=false",
    ...(ollama ? ["-e", `OLLAMA_URL=${ollama}`] : []),
    IMAGE, "bash", "-c", script,
  ],
  { encoding: "utf8", maxBuffer: 1 << 24, stdio: ["ignore", "pipe", "inherit"] },
);

const ranAt = new Date().toISOString().slice(0, 10);
for (const chunk of stdout.split("@@@ ").slice(1)) {
  const nl = chunk.indexOf("\n");
  const id = chunk.slice(0, nl).trim();
  const code = readFileSync(resolve(ROOT, DIR, `${id}.py`), "utf8");
  out[id] = { code, output: chunk.slice(nl + 1).replace(/\s+$/, ""), ranAt, image: IMAGE, packages: PACKAGES };
  console.log(`captured ${id}: ${out[id].output.split("\n").length} lines`);
}
writeFileSync(resolve(ROOT, OUT), JSON.stringify(out, null, 2) + "\n");
