# Module 08 coverage checklist (Prompt Engineering)

Status: **plan approved 2026-12-05: BANKING77 + GSM8K, small model stays qwen2.5-coder:1.5b, record with Ollama later** (start with work that needs no new recordings). Branch `m08-prompt-engineering`.
Lesson 1 (`prompt-anatomy`) done; steps 2–9 keep the old 8-ticket views until converted.

Checked against the owner's reference book (*Hands-On Large Language Models*, ch. 6, in git-ignored `reference/`) as a
**topic checklist only**: no text, figures, code or example data is taken from it.

## Today's module vs the book

The current module has 10 one-paragraph steps on one task: extract four JSON fields from 8 hand-written bank tickets,
recorded on gemma4:12b and qwen2.5-coder:1.5b (16 prompt variants × 8 tickets × 4 samples). Eight easy cases can't
separate prompts: gemma4 scores 100% with every variant, so "few-shot doesn't help" and "CoT hurts" are claims about
an easy task, not about the techniques. Module 06 found the same with its hand-written tickets and moved to BANKING77.

| Topic in the book (ch. 6) | Today | Planned lesson |
| --- | --- | --- |
| Choosing and loading a generation model; chat templates and roles | no templates | 1 `prompt-anatomy` |
| Controlling output: temperature, top_p (covered in Module 04) | link only | 1 (recap), 7 `self-consistency` |
| Basic ingredients of a prompt: instruction, data, output indicator | yes, shallow | 1 `prompt-anatomy` |
| Instruction-based prompting: specificity, hallucination guards, order (primacy/recency) | no | 2 `instructions` |
| Complex prompts: persona, context, format, audience, tone | role only | 2 `instructions`, 3 `roles` |
| In-context learning: zero/one/few-shot, example format | yes, 8 tickets | 4 `few-shot` |
| Chain prompting: breaking a task into steps | one demo | 8 `chaining` |
| Chain-of-thought (few-shot and zero-shot "think step by step") | yes, easy task | 6 `cot` |
| Self-consistency: sample several answers, vote | no | 7 `self-consistency` |
| Tree-of-thought | no | 8 `chaining` (explained, one recorded demo) |
| Output verification: examples, grammar / constrained sampling | JSON schema only | 5 `structured` |

## Added beyond the book (primary sources)

- Measuring prompts properly: a test set big enough to separate variants, accuracy with confidence intervals, paired
  comparisons (McNemar / bootstrap), sample-to-sample variance at temperature > 0 → every lesson, taught in 9.
- Example selection: random vs nearest-neighbour examples (Liu et al. 2022, "What makes good in-context examples"),
  label balance and order sensitivity (Lu et al. 2022) → 4.
- Zero-shot CoT (Kojima et al. 2022), few-shot CoT (Wei et al. 2022), self-consistency (Wang et al. 2023): measured on
  a reasoning benchmark where they are known to matter → 6–7.
- Constrained decoding: what a JSON-schema grammar does to the token distribution (Ollama `format`), validity vs
  accuracy → 5.
- Cost: prompt and output tokens and latency for every variant, beside accuracy.

## Proposed lessons (9, the deep format)

| # | id | Build it (Python, in the browser) | Measured on |
| --- | --- | --- | --- |
| 1 | `prompt-anatomy` | render a chat template by hand; count prompt tokens | the same query through two models' templates |
| 2 | `instructions` | label-list prompt builder; parse a free-text answer to a label | BANKING77 intents: vague vs specific instructions, label order |
| 3 | `roles` | system vs user placement; score per-variant accuracy | BANKING77: persona / audience / tone variants |
| 4 | `few-shot` | kNN example selection with embeddings; balanced sampling | BANKING77: 0/1/5 shots, random vs nearest, order shuffles |
| 5 | `structured` | JSON-schema validation; a toy grammar mask over tokens | extraction: free text vs JSON mode vs schema |
| 6 | `cot` | answer extraction from reasoning text; accuracy and token cost | GSM8K: direct vs zero-shot CoT vs few-shot CoT |
| 7 | `self-consistency` | majority vote over k samples; accuracy-vs-k curve | GSM8K: 10 samples per problem at temperature 0.7 |
| 8 | `chaining` | a two-step chain with checks between steps | extraction then reply; a small tree-of-thought search |
| 9 | `evaluate-prompts` | McNemar test and bootstrap CI for two prompts | all recorded variants, re-ranked with error bars |

Data (to confirm): BANKING77 test queries (CC BY 4.0, as Modules 06–07) for lessons 2–4 and 9; GSM8K test problems
(MIT) for 6–7; for 5 and 8, a labelled extraction set (to be decided: existing 8 tickets are too few).
Models: gemma4:12b (temperature 0, recorded) and one small model for contrast. Recordings need Ollama reachable from
WSL (it was not on 2026-12-04).

## Findings so far (verified)

- **Lesson 1, templates** (`scripts/record-m08-templates.py`, Hugging Face tokenizers, transformers 5.22.2): the same
  system + user message is 29 tokens for gemma4:12b and 24 for qwen2.5-coder:1.5b. Qwen's template adds its default
  system prompt ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", 16 tokens) when no system
  message is given; an empty system message stays empty. Gemma 4 strips whitespace around messages (Qwen keeps it),
  calls the assistant "model", drops earlier thinking from past turns, and with thinking off ends the generation
  prompt with an empty thought channel `<|channel>thought\n<channel|>`; thinking on puts `<|think|>` in the system turn.
- **Ollama uses the same templates**: Module 06's recorded `prompt_eval_count` equals the Hugging Face template's token
  count for all 3,200 prompts (2 models × 4 prompts × 400 test queries), so every qwen prompt in Module 06 carried the
  default system prompt. The exercise templates match the official ones on 3,000 random conversations.
- **Parts and cost** (Module 06's runs): 85–98% of each prompt is the same in every request; the category list is
  47 (names) or 163 (descriptions) gemma tokens, the 20 examples 467. gemma's median request time grows from 89 ms
  (names) to 239 ms (few-shot) although few-shot answers are shorter; qwen stays at 23–27 ms. Descriptions lift
  accuracy (gemma 75.0 → 88.3%, qwen 55.8 → 71.8%); examples move gemma by one query in 400 (88.5 → 88.8%).
