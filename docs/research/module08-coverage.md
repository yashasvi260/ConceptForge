# Module 08 coverage checklist (Prompt Engineering)

Status: **plan approved 2026-12-05: BANKING77 + GSM8K, small model stays qwen2.5-coder:1.5b.** 2026-12-06: owner decided **no new model recordings for lessons 3–9** (see "Without new recordings" below). Branch `m08-prompt-engineering`.
Lessons 1–9 done: every step of Module 08 is a deep lesson.
Lesson 3 (`roles`) built without new model runs (owner's decision, 2026-12-06): data from the official templates (`data/templates.json`) and the prompt tokens of lesson 2's and Module 06's runs; persona effects cited from Zheng et al. 2024, not measured.
Lesson 4 (`few-shot`) built without new model runs: Module 06's recorded letters and few-shot runs compared query by query, and example selection computed from Module 06's MiniLM vectors (now copied into lesson.json as `m06.train` and `m06.vectors`).
Lesson 5 (`structured`) built without new model runs: the module's original 8-ticket extraction recordings (Ollama 0.40.18, 16 prompt combinations × 8 tickets × 4 samples, token log-probabilities for sample 0), copied into lesson.json as `extraction` (outputs of every run; tokens for the 16 direct schema runs per model without a system message and 3 reasoning-field runs).
Lesson 6 (`cot`) built without new model runs: GSM8K's reference solutions (200 test problems, written by people) for the prompts, the answer readers and the step checker; the extraction recordings' direct vs reasoning-first answers, compared in pairs (lesson.json now also carries `gsm8k` and each extraction run's `ms`, Ollama's total_duration). Effects of CoT on maths accuracy are cited (Wei et al., Kojima et al., Sprague et al.).
Lesson 7 (`self-consistency`) built without new model runs: the extraction recordings' temperature-0 answer and three samples at 0.8 per prompt and ticket, voted field by field; agreement between samples and the token probability of each value compared as confidence signals (lesson.json now also carries every temperature-0 run's tokens as `extraction.lp`: lengths and log-probabilities). The vote's effect on GSM8K is cited (Wang et al.); the binomial majority curve is computed. Replaces the old probability inspector (BuilderViews.tsx, probs.ts removed).
Lesson 8 (`chaining`) built without new model runs: gemma4:12b's recorded two-step chain (step 1 = the extraction combination r1f1c0s1, identical text; step 2's prompts, replies, token counts and times now in lesson.json as `extraction.chain`), qwen2.5-coder:1.5b's answers to the same step-1 prompt, the checks between the steps run on every recorded temperature-0 extraction answer, and a breadth-limited search on the game of 24 with a rule-based scorer (puzzles enumerated, not taken from 4nums.com). Tree-of-thought results with a model are cited (Yao et al.). Replaces the old ChainView (views/shared.tsx removed with it).
Lesson 9 (`evaluate-prompts`) built without new model runs: the eleven prompts already recorded on Module 06's 400 test queries (lesson 2's nine variants, Module 06's letters and few-shot), compared with Wilson intervals, McNemar's exact test, paired and unpaired intervals for the difference, the bootstrap, best-of-11 selection on random half splits, Holm's correction over all 55 pairs, and a sample-size formula. Replaces the old recap view (views/LessonViews.tsx removed).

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

### Without new recordings (owner's decision, 2026-12-06)

The "Measured on" column above is superseded for lessons 3–9. They are built only from data already in the repo plus
deterministic computation. Effects on model answers that we have not recorded (personas, chain of thought,
self-consistency, schema-constrained output) are taught from published results, cited as the papers' numbers, never as ours.
Data already available:
- the two chat templates and tokenizers (`data/templates.json`, lesson 1);
- lesson 2's runs (`data/instructions.json`: 11 prompt variants × 2 models, 400 in-scope + 201 out-of-scope queries);
- Module 06's runs (`m06.runs`: names, descriptions, letters and **fewshot** prompts × 2 models × 400 queries), which
  give lesson 4 a real zero- vs few-shot comparison and lesson 9 several prompt pairs to test;
- GSM8K problems and reference answers (`data/gsm8k.json`, text only: no model answers).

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
- **Lesson 2, instructions** (`scripts/record-m08-instructions.mjs`, Ollama 0.40.19, temperature 0, 2 models × 11 runs):
  re-running Module 06's names and descriptions prompts reproduced all 1,600 answers character for character. Bare
  prompt (no format line, message unlabelled): gemma 267 exact / 271 parsed of 400, and 6 times it asked for the
  customer's message (all 8 non-category answers were to questions); qwen 117 exact / 139 parsed, 222 answers
  unknown_payment. Five category orders of the descriptions prompt: gemma 86.0–89.5%, qwen 58.3–71.8% (Module 06's
  order was qwen's best; descriptions' gain over names shrinks to 2.5–10.7 points when shuffled). No list-position
  bias (gemma 9.0–11.4% per position); qwen over-uses delivery_time (87–109 of 400 in every order). Message first:
  gemma 36 answers changed (+10/−20), qwen 99. Checked and rejected: message-first was not slower to evaluate
  (no prefix-cache effect visible). None guard on 201 out-of-scope queries (3 × 67 other intents): gemma answered
  none 130 times for −3 in scope; the 15 intents it never caught are neighbours of our ten; qwen 40 of 201, and the
  sentence changed 36 in-scope answers (−17 right).

- **Lesson 3, roles** (`deep/worked/roles.py`, no model runs):
  - Qwen's template adds a 21-token default system turn to every prompt without a system message. Every recorded qwen
    prompt was sent that way: 25.6% of lesson 2's bare prompt, 3.2% of Module 06's few-shot prompt. Gemma adds none.
  - Both templates spend 5 tokens of markup per message (opening token, role, newline, closing token, newline), from the
    recorded "two turns" vs "system and user" renderings; Module 06's 20 examples as turns = 40 messages = 200 tokens.
  - Role injection (`scripts/check-m08-role-injection.py`, transformers 5.22.2, tokenizers only, run 2026-12-07): both
    official templates copy a user message's text unchanged, so a message containing the model's own markup renders as
    4 turns where 2 were sent; each model's own tokenizer makes the forged markers real control tokens (Qwen: 5
    `<|im_start|>` + 4 `<|im_end|>`, 39 tokens; Gemma 44); the other model's markup is plain text; with
    `split_special_tokens=True` the prompts become plain text (77 and 70 tokens). Ollama's behaviour was not checked.
  - Sources checked against their arXiv abstracts: Zheng et al. 2311.10054 (Findings of EMNLP 2024: 162 roles,
    4 families, 2,410 questions; personas don't improve performance, effect largely random); Wallace et al. 2404.13208
    (instruction hierarchy, GPT-3.5); Greshake et al. 2302.12173 (indirect prompt injection, incl. Bing's GPT-4 chat).
  - The readability exercise was dropped (it scored replies that were never recorded).

- **Lesson 4, few-shot** (`deep/worked/few-shot.py`, no model runs):
  - Module 06's letters vs few-shot prompts (identical but for 20 examples, 2 per category in category order), query
    by query: gemma4:12b 354 → 355 right with 36 answers changed (16 gained, 15 lost); qwen2.5-coder:1.5b 214 → 230
    with 185 changed (61 gained, 45 lost). qwen's I (not_received) answers went 60 → 0 and J (pending_transfer, last
    category, examples last) 25 → 150. All 1,600 answers parse as a letter.
  - Selection by MiniLM cosine similarity over the 400 training queries: the single nearest training query has the
    right category for 359 of 400 test queries (89.75%), above gemma's few-shot 355 and Module 06's trained MiniLM head
    (87.75%). 4 nearest: category among them for 389, 83.8% of examples share it. Module 06's fixed 20: the most
    similar of them is right for 269. Random k examples cover a category with probability 1 − C(360,k)/C(400,k).
  - Effects of similar examples on model accuracy are cited, not measured: Liu et al. 2101.06804 (retrieval beats
    random for GPT-3), Lu et al. 2104.08786 (ACL 2022, order sensitivity), Min et al. 2202.12837 (EMNLP 2022, random
    labels barely hurt across 12 models), Zhao et al. 2102.09690 (ICML 2021, majority-label and recency bias); all
    checked against their arXiv abstracts.

- **Lesson 5, structured** (`deep/worked/structured.py`, no model runs; data: the module's original extraction
  recordings, Ollama 0.40.18):
  - Without the schema, 128 direct answers per model: `json.loads` reads gemma 30 / qwen 31 (gemma fenced all 64
    without examples and 34 of 64 with bare-JSON examples); fence removal gemma 128 / qwen 123; last {…} block 128 / 128.
    Reasoning-first answers: only the last-block reader finds them (gemma 128, qwen 127). Schema fit: gemma 256/256;
    qwen 232/256 (amount as string 13, category off the list 10, one `//` comment).
  - With the schema, all 512 answers parse as written, fit it, and have keys in the schema's order.
  - The recorded log-probabilities are the model's own, before the mask (the written token can have p < 0.001). All
    35 temperature-0 runs with token data began with an override (gemma: ``` at p = 1.000 → `{`); 6 later overrides,
    all qwen: x7 payment 0.300 (not an enum value) → loan 0.297 (right; without the schema the same prompt answered
    loan directly); reasoning key forced first (model wanted category, 0.98–0.99); x3 reasoning closed by its own quote
    mark at "The category is \"" (wanted "fra", 0.462), then answered account (gold card; unconstrained: card); x5
    null for category ruled out. The exercise's prefix test agrees with Ollama on every recorded token except one
    newline Ollama refused after `"currency": null` (x3, token 79).
  - Valid is not right: qwen fields right 113 → 115 of 128 at temperature 0 (417 → 445 of 512 over all samples),
    reasoning-first 96 → 105; gemma 128 in all four groups. The x3 schema run (with examples) invented currency USD.
    qwen reasoning shortened from 195 to 99 output tokens per answer with the schema.
  - Sources checked against their abstracts / pages: Willard & Louf 2307.09702 (FSM-guided generation, Outlines);
    Tam et al. 2408.02442 (format restrictions reduce reasoning, stricter more); Geng et al. 2305.13971 (EMNLP 2023);
    Beurer-Kellner et al. 2403.06988 (subword misalignment); Ollama structured-outputs docs (format = "json" or a
    schema; also put the schema in the prompt; temperature 0).

- **Lesson 6, cot** (`deep/worked/cot.py`, no model runs):
  - GSM8K reference solutions (200 test problems): 2–8 lines (50 with 2, 67 with 3, 43 with 4). Answer readers: the
    first number is the answer for 5, the last number for 196 (the 4 misses end on a number from the question, e.g.
    "459 / 51 = 9 minutes for the lighthouse to blink 459 times"), the number after an added "The answer is" line for
    200. The step checker ("numbers and + − × ÷ = number", % read as a share or as points) finds 545 of the 700 "=" signs,
    in 169 problems, all right; the rest have units or algebra between the numbers.
  - Extraction recordings, direct vs reasoning first (no schema, 4 prompts × 8 tickets × 4 samples = 128 pairs per
    model): gemma4:12b 31 → 125 output tokens per answer, median 204.5 → 682.5 ms, all 512 fields right both ways.
    qwen2.5-coder:1.5b 33 → 195 tokens (5.8×), 84.5 → 437.5 ms, fields right 417 → 367; per field, pair by pair:
    urgent 110 → 82 (+10 −38), category 81 → 79 (+20 −22), amount 115 → 105, currency 111 → 101; 17 reasoning answers
    went on writing after the JSON. Ticket x1 at temperature 0: direct all 4 right; reasoning first reasoned "at home in
    Leeds, so they don't need help immediately" (urgent false) and answered transfer for fraud. All recordings had
    thinking off (`think: false`).
  - Few-shot CoT prompt with the 8 GSM8K training examples: 3,100 characters for problem 1, 1,744 with answers only.
  - Sources checked against the papers' own text (PDFs from arXiv, extracted with pypdf): Wei et al. 2201.11903
    (Table 2: PaLM 540B GSM8K 17.9 → 56.9, GPT-3 175B 15.6 → 46.9, GPT-3 350M–6.7B all lower with CoT, 1.3B 2.4 → 0.5;
    §3.3 ablations: equation only helps little on GSM8K, dots and reasoning after the answer ≈ baseline); Kojima et al.
    2205.11916 (text-davinci-002 GSM8K 10.4 → 40.7, MultiArith 17.7 → 78.7; two prompts, "Therefore, the answer (arabic
    numerals) is", first-number cleansing); Sprague et al. 2409.12183 (ICLR 2025: 100+ papers, 20 datasets × 14 models,
    gains mainly math/logic, MMLU ≈ direct unless "="); Turpin et al. 2305.04388 (answer always "(A)" bias, up to 36%
    drop on 13 BBH tasks, explanations don't mention it); Cobbe et al. 2110.14168 (calculator annotations; calculator
    overrides sampling at test time).

- **Lesson 7, self-consistency** (`deep/worked/self-consistency.py`, no model runs; data: the extraction recordings,
  16 prompts × 8 tickets, sample 0 at temperature 0 with token log-probabilities, samples 1–3 at 0.8):
  - Field by field (128 per field): gemma4:12b right on every field at temperature 0, in every sample and in the vote;
    all three samples agree with temperature 0 on all 512 fields. qwen2.5-coder:1.5b, temperature 0 / one sample at
    0.8 (mean) / vote of the 3 samples: category 86 / 76.7 / 87, amount 122 / 114.3 / 124, currency 116 / 109.3 / 117,
    urgent 105 / 100.3 / 112; total 429 / 400.3 / 440. The vote fixed 33 fields and broke 22 (x8 urgent fixed; x7
    category loan → account broken; x5 currency: two samples wrote the string "null" and outvoted null). Rules: answers
    read with lesson 5's reader; unreadable answers don't vote; null is a value; currency upper-cased; a tie goes to the
    value seen first (x1 reasoning first: fraud vs account, fraud first and right).
  - Agreement (samples of 3 giving the temperature-0 value) on qwen's 512 fields: 0 → 3 of 30 right, 1 → 30 of 53,
    2 → 107 of 134, 3 → 289 of 295. Value probability (product of the probabilities of the tokens overlapping the
    value; 726 of 1,024 values start inside a token, e.g. ` "fraud`): x1 reasoning first "transfer" 0.9991, urgent false
    0.9576, both wrong, no sample agreeing. 35 wrong fields have probability > 0.9, all from reasoning-first prompts.
    AUC (right above wrong, ties half): agreement 0.874, probability 0.718 (unreadable temperature-0 answers score
    −1 and agree with nothing). Reviewing 217 fields (those not unanimous): 77 of 83 errors by agreement, 52 by lowest
    probability.
  - Binomial majority (a tie counts half): p 0.7 → 0.784 (k 3), 0.901 (9), 0.996 (40); p 0.4 → 0.352, 0.267, 0.102;
    17 answers to reach 95% at p 0.7, 41 to reach 90% at 0.6.
  - Sources checked against the papers' own text: Wang et al. 2203.11171 (ICLR 2023; Table 2: PaLM-540B GSM8K
    56.5 → 74.4, code-davinci-002 60.1 → 78.0, 40 paths, PaLM T = 0.7, top-k 40; Table 1: majority vote 74.4 vs
    normalised weighted sum 74.1; "5 or 10" paths suggested, performance "saturates quickly"; consistency highly
    correlated with accuracy, Figure 5); Manakul et al. 2303.08896 (SelfCheckGPT: sampled responses diverge on
    hallucinated facts, black-box, compared with grey-box probability methods); Chen et al. 2311.17311 (Universal
    Self-Consistency: an LLM selects the most consistent answer, for free-form outputs).

- **Lesson 8, chaining** (`deep/worked/chaining.py`, `deep/worked/chaining-search.py`, no model runs):
  - The chain (gemma4:12b, temperature 0, `data/recordings/chain.json`): step 1's 8 answers are byte-identical to the
    extraction run r1f1c0s1 sample 0; all 8 right, all pass the checks; step 2's recorded prompts are rebuilt exactly
    from the template with step 1's output (and with step 1's values written back as compact JSON, which here is the
    same text); all 8 replies repeat the amount (x4 as "fifty euro"), add no number the message lacks, and are two
    sentences. Tokens per ticket: step 1 272–287 in / 18–22 out, step 2 94–111 in / 31–47 out; both steps 401–660 ms.
  - qwen2.5-coder:1.5b on the same step-1 prompt: 4 of 8 wrong (x3 account + a USD the message doesn't have, x5
    currency "NULL", x6 and x8 account). The checks stop x3 and x5; x6 and x8 would reach step 2 as account.
  - Checks (readable; if the message names a currency by code, symbol or word, the amount is one of its numbers in
    digits or words and the currency one it names, else both null) on every temperature-0 answer, 16 prompts × 8
    tickets: gemma 0 stopped of 0 wrong; qwen 13 of 62 wrong answers stopped, 0 right stopped, 49 wrong passed. The
    49 have every amount and currency right: 33 wrong categories, 20 wrong urgency. Adding lesson 7's agreement (stop
    unless all 3 samples at 0.8 agree with temperature 0 on every field): 62 of 62 wrong stopped, 46 right stopped.
    Across all prompts the answers were fenced in ``` 49 (gemma) and 56 (qwen) times of 128; qwen wrote "NULL" twice.
  - Search: 1,362 of the 1,820 sets of four numbers from 1 to 13 can make 24 (computed; the same count 4nums.com
    lists). Scorer: two numbers left, 1 if one step makes 24 else 0; three left, minus the distance of the number
    nearest 24. Keeping b per step: b 1 → 457 solved (33.6%), 47.3 states scored per puzzle; 2 → 679, 67.3; 3 → 830,
    86.3; 5 → 1,021 (75.0%), 120.2; 10 → 1,195 (87.7%), 189.9. Every puzzle is solved by b = 33. 1 2 4 7: b = 1 keeps
    4 × 7 = 28 and fails after 51 states, b = 3 finds 4 + 7 = 11, 1 + 11 = 12, 2 × 12 = 24 after 91 (691 states
    without pruning). 3 3 8 8 needs b = 11 (its solution goes through 8 ÷ 3).
  - Sources checked against the papers' own text: Yao et al. 2305.10601 (NeurIPS 2023; game of 24, GPT-4, 100 games
    indexed 901–1,000 of 4nums.com's 1,362: IO 7.3%, CoT 4.0%, CoT-SC k = 100 9.0%, ToT b = 1 45%, b = 5 74%; value
    prompt "sure/maybe/impossible", sampled 3 times per thought; Table 7: ToT 5.5k completion tokens per case vs 6.7k
    for 100 CoT samples, best of 100 CoT 49%); Wu et al. 2110.01691 (CHI 2022, AI Chains: 20-person study, chaining
    improved outcome quality, transparency, controllability and sense of collaboration; users "unit-tested" parts).

- **Lesson 9, evaluate-prompts** (`deep/worked/evaluate-prompts.py`, no model runs; answers read with lesson 2's parser,
  none counted as an answer for guard, and Module 06's letters for letters and few-shot):
  - Eleven prompts on the same 400 queries: gemma4:12b 271 (bare) to 358 (shuffle1); its nine strongest 343–358, every
    95% Wilson interval reaching into the best's (86.1–92.1%). qwen2.5-coder:1.5b 139 (bare) to 287 (descriptions,
    67.1–75.9%), five other intervals reaching into it. 8 of 8 right: 67.6–100%. Half-width ±3.2 points at 88% on 400
    queries, ±22.5 on 8. On 50 random queries (MINSTD draw 3) message-first, ninth on 400, tops gemma's list.
  - McNemar (exact, two-sided): letters → fewshot gemma 15/16 p = 1.000, qwen 45/61 p = 0.145; names → descriptions
    gemma 5/58, qwen 10/74, both p < 0.001; descriptions → reversed gemma 17/8 p = 0.108, qwen 55/20 p < 0.001;
    descriptions → shuffle2 qwen 62/8; reversed → shuffle1 gemma 3/17 p = 0.003 although the Wilson intervals overlap.
    No gemma order differs from the original at 5% (p 0.108–1).
  - Difference intervals (normal, paired vs unpaired): gemma letters → fewshot +0.2, −2.5 to +3.0 vs −4.2 to +4.7; qwen
    +4.0, −1.0 to +9.0 vs −2.9 to +10.9. A seeded paired/unpaired bootstrap (2,000 resamples) agrees within 0.6 points.
  - Best of 11 on 200 queries, scored on the other 200 (1,000 MINSTD splits): gemma picks shuffle1 58% of splits, 7
    prompts ever picked, 89.9% where picked vs 88.5% elsewhere (+1.4 points); qwen descriptions 96%, 3 prompts, +0.3.
  - 55 pairs: gemma 23 at p < 0.05, 19 after Holm, all involving bare or names; qwen 37 → 32.
  - Queries for 80% power (normal approximation, 5% two-sided), disagreement 8% / 27%: 2 points 1,568 / 5,296; 4 points
    391 / 1,323; 10 points 61 / 210. A simulation of the exact test at those sizes gave 76–79% power (exact McNemar is
    conservative), so the lesson calls them minimums.
  - Sources checked against the papers' own text: Miller 2411.00640 (five recommendations: CLT standard errors,
    clustered SEs, resampling answers and next-token probabilities, paired differences, power analysis; paired
    differences a "free" variance reduction); Card et al. 2010.06595 (EMNLP 2020: McNemar the standard paired test for
    classifiers; MT test sets of 2,000 sentences ≈ 75% power for 1 BLEU; underpowered experiments exaggerate findings);
    Dror et al. ACL 2018 P18-1128 (test-selection protocol; McNemar, bootstrap); Berg-Kirkpatrick et al. EMNLP 2012
    D12-1091 (paired bootstrap, any metric incl. F1 and BLEU; test information degrades under domain shift); Sclar et al.
    2310.11324 (ICLR 2024: up to 76 accuracy points between meaning-preserving formats on LLaMA-2-13B; format performance
    weakly correlated between models).
