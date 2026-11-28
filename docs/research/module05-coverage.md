# Module 05 coverage checklist (How Models Learn)

Status: **all 8 lessons built (2026-11-28).** Checked on 2026-11-27 against the owner's reference book (*Hands-On Large
Language Models*, in git-ignored `reference/`) as a **topic checklist only**: no text, figures, code or example data
is taken from it. Explanations, examples and exercises are our own; facts come from the primary sources in
`part1-sources.md` and from our recorded runs.

## What the book covers that Module 05 must cover too

| Topic in the book | Where the book has it | Where we teach it |
| --- | --- | --- |
| Pre-training = self-supervised next-token prediction → base / foundation model | Ch. 1 (training paradigm), Ch. 12 (three training steps) | Lesson 1 `next-token-loss`, "The text is its own label" |
| Masked language modelling as the encoder objective | Ch. 1, Ch. 11 (continued pre-training) | Lesson 1, "Perplexity, bits per character…" (contrast paragraph) |
| Perplexity as an evaluation, and what it misses | Ch. 12 (word-level metrics) | Lesson 1, last concept part |
| Learning rate, epochs (keep few when fine-tuning), weight decay | Ch. 11–12 (training arguments) | Lesson 3 (learning rate), lesson 4 (weight decay), lesson 5 (epochs) |
| AdamW, cosine schedule, warm-up ratio (avoid early divergence) | Ch. 12 (SFT and DPO configs) | Lesson 4 `adam-schedules` |
| Evaluation set to catch overfitting | Ch. 11 | Lesson 5 `batches-overfitting` |
| Gradient accumulation (effective batch size) | Ch. 12 | Lesson 5 |
| Mixed precision (fp16), gradient checkpointing | Ch. 12 | Lesson 6 `training-memory` |
| Mapping concepts to `TrainingArguments` | Ch. 11–12 | Lesson 8 `recap`, lab "TrainingArguments" (15 settings, defaults read from transformers 5.22.2) |

## What the book does not cover (primary sources only)

- Cross-entropy derived from information theory, ln V as the starting loss, baselines, bits per character → lesson 1.
- Derivatives, the chain rule, backpropagation, p − y at the logits, gradient checking → lesson 2 (Rumelhart et al. 1986).
- Gradient descent, momentum, the loss landscape → lesson 3.
- How Adam works, AdamW's decoupled decay → lesson 4 (Kingma & Ba 2015; Loshchilov & Hutter 2019).
- Memory per parameter during training → lesson 6 (Rajbhandari et al. 2020, ZeRO).
- Scaling laws, compute ≈ 6ND, Chinchilla, training past compute-optimal → lesson 7 (Kaplan et al. 2020; Hoffmann et al. 2022;
  Besiroglu et al. 2024; Llama 3 §3.2.1), with our own IsoFLOP sweep.
- A complete training loop with hand-written gradients → lesson 8 (Bengio et al. 2003 for the fixed-window model).
