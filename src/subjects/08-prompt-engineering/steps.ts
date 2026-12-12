import type { LessonStep } from "../../core/types";

/**
 * Curriculum v2, Module 08 (plan: docs/research/module08-coverage.md). Every step is a deep lesson, built on Module 06's
 * BANKING77 queries, GSM8K and the recordings in data/lesson.json.
 */
export const steps: LessonStep[] = [
  {
    id: "prompt-anatomy",
    deep: true,
    title: "What the model actually reads",
    summary: "Your messages reach the model as one string built by its chat template. See that string, its parts, and what each part costs.",
    body: [
      "A **chat template** wraps each message in special tokens and ends with the opening of the assistant's turn. Templates differ: the same two messages are 29 tokens for gemma4:12b and 24 for qwen2.5-coder:1.5b, and Qwen adds its own system prompt when you send none.",
      "Module 06's prompts have an instruction, a category list, a format line, sometimes examples, the message and an output indicator. Only the message changes, so 85% to 98% of each prompt is paid again on every request.",
    ],
    tryIt: "Send qwen2.5-coder a lone user message and find the tokens you didn't write.",
    keyTakeaway: "Look at the rendered prompt, not the message list; count each part's tokens, and keep the fixed parts first.",
    callout: "prompt tokens = template tokens + Σ message tokens",
    view: "anatomy-template",
  },
  {
    id: "instructions",
    deep: true,
    title: "Say exactly what you want",
    summary: "Make a prompt more specific, move its parts around, give it a way out, and measure each change on 400 queries, reading the answers with a parser you write.",
    body: [
      "A bare request let gemma4:12b mistake customers' questions for instructions and made qwen2.5-coder:1.5b answer in sentences; a format line, a labelled message and an output indicator fixed both, and category descriptions added 53 and 64 right answers.",
      "The same words in five category orders put qwen anywhere from 58.3% to 71.8%. A none guard made gemma refuse 130 of 201 out-of-scope messages for 3 in-scope answers; qwen refused 40.",
    ],
    tryIt: "Find a qwen answer that an exact-match scorer marks wrong although it names the right category.",
    keyTakeaway: "Mark the data, define the answer, parse what comes back, and measure every change in more than one arrangement.",
    callout: "accuracy = |{i : parse(answerᵢ) = labelᵢ}| / n",
    view: "instructions-specific",
  },
  {
    id: "roles",
    deep: true,
    title: "Roles: who wrote what",
    summary: "System, user and assistant messages have different authors. Lay them out, read a rendered prompt back into turns, and see a customer's message forge a system turn.",
    body: [
      "The **system** message is the developer's standing instructions; **user** messages come from people you can't vouch for; **assistant** messages are the model's answers, or examples you write as if they were. Qwen's template adds its own system message when you send none: 21 tokens, a quarter of lesson 2's bare prompt.",
      "Roles exist only in the template's markup, which copies text unchanged: a message containing the model's own markup renders as 4 turns where 2 were sent. Personas, on the published evidence, don't improve accuracy on average.",
    ],
    tryIt: "Write a customer message that forges a system turn, then strip the markers and try to beat the stripping.",
    keyTakeaway: "Your rules go in the system message, others' text in user turns; strip template markers from anything you didn't write.",
    callout: "turns in the prompt = messages sent, unless someone else's text can close a turn",
    view: "roles-turns",
  },
  {
    id: "few-shot",
    deep: true,
    title: "Examples in the prompt",
    summary: "Compare a prompt with and without 20 examples query by query, then choose examples per query by similarity and see what they already give away.",
    body: [
      "Twenty examples moved gemma4:12b from 354 to 355 right answers by changing 36; qwen2.5-coder:1.5b gained 16 by changing 185, stopped answering I and answered J, whose examples come last, 150 times.",
      "Choosing examples by **similarity** puts the query's category among its 4 examples for 389 of 400 queries, and the single nearest training query alone is right 89.75% of the time: a baseline the prompt must beat.",
    ],
    tryIt: "Find a query where the nearest examples disagree, and see what Module 06's fixed set gave it instead.",
    keyTakeaway: "Compare query by query, retrieve examples per query but report their own vote, balance and vary the order.",
    callout: "examples(q) = argmax-k over training x of cos(q, x)",
    view: "fewshot-effect",
  },
  {
    id: "structured",
    deep: true,
    title: "Structured output: JSON you can rely on",
    summary: "Read JSON answers defensively, check them against a schema, and replay how a schema masks the model's tokens during generation, from recorded probabilities.",
    body: [
      "Asked in words, gemma4:12b fenced its JSON and qwen2.5-coder:1.5b broke the schema in 24 of 256 answers: amounts as strings, categories not on the list, a comment inside the JSON. With a schema as Ollama's `format`, every answer fit.",
      "The recorded probabilities show how: gemma gave ``` a probability of 1.000 and the schema made it write {. The mask turned a qwen answer of payment, which isn't a category, into loan, its second choice at 0.297 against 0.300, and cut another answer's reasoning short at a quote mark. Fields right moved only from 113 to 115 of 128.",
    ],
    tryIt: "Step through qwen's reasoning on ticket x3 to the token where the schema cut it off.",
    keyTakeaway: "A schema guarantees the shape, not the values: check validity and correctness separately, and put the reasoning field first.",
    callout: "p′(t) = p(t) · allowed(t) / Σᵤ p(u) · allowed(u)",
    view: "structured-read",
  },
  {
    id: "cot",
    deep: true,
    title: "Chain-of-thought: reasoning before the answer",
    summary: "Ask for the steps before the answer, read the answer out of the reasoning, check its arithmetic, and see what reasoning cost and changed on the module's recorded tickets.",
    body: [
      "**Chain-of-thought** prompting asks the model to write its reasoning before the answer, with worked examples or with \"Let's think step by step\". In the papers it lifted PaLM 540B on GSM8K maths problems from 17.9% to 56.9%, and it made small models worse.",
      "On this module's extraction tickets, reasoning first made gemma4:12b write 4 times as many tokens for the same perfect score, and made qwen2.5-coder:1.5b lose the urgent field 38 times while gaining it 10. In 200 GSM8K reference solutions the last number is the answer in 196: ask for a marked answer line.",
    ],
    tryIt: "Open ticket x1 for qwen2.5-coder:1.5b and find the sentence where its reasoning goes wrong.",
    keyTakeaway: "Reason before answering where the task needs steps; ask for a marked answer line, check the steps you can, and measure what it costs.",
    callout: "latency ∝ output tokens (one forward pass each)",
    view: "cot-steps",
  },
  {
    id: "self-consistency",
    deep: true,
    title: "Self-consistency: ask several times, take the vote",
    summary: "Sample several answers, read each into values and take the most common; then use how much the samples agree to decide which answers a person should check.",
    body: [
      "**Self-consistency** samples several answers at a temperature above 0 and keeps the most common final answer. In the paper, 40 sampled reasoning paths lifted PaLM 540B on GSM8K from 56.5% to 74.4%. A vote helps only while each answer is right more often than not and the errors differ from sample to sample.",
      "On this module's tickets, one qwen2.5-coder:1.5b sample at temperature 0.8 got fewer fields right than its temperature-0 answer (400.3 against 429 of 512), and a vote of three got more (440). How often the samples agree with each other is also a confidence signal. Sending the 217 fields where they disagree to review catches 77 of qwen's 83 wrong fields. Sending the 217 with the lowest token probability catches 52.",
    ],
    tryIt: "Open ticket x1, reasoning first, for qwen2.5-coder:1.5b: compare its token probability for \"transfer\" with what its three samples say.",
    keyTakeaway: "Vote on values read out of several samples, and use their agreement to route doubtful answers to review; check on labelled data that both pay for the extra runs.",
    callout: "P(majority right) = Σ_{r > k/2} C(k, r) · pʳ · (1 − p)ᵏ⁻ʳ",
    view: "sc-vote",
  },
  {
    id: "chaining",
    deep: true,
    title: "Prompt chaining: one job per prompt, checks in between",
    summary: "Split a task into prompts that each do one job, check what passes between them, and see what branching steps (tree of thoughts) add.",
    body: [
      "A **chain** passes the output of one prompt into the next: step 1 extracts the ticket's fields, step 2 writes the reply from them. Each step can be tested on its own, and step 1's values can route the ticket before any reply exists. Whatever step 1 gets wrong, step 2 builds on.",
      "Checks between the steps stop what rules can see. On qwen2.5-coder:1.5b's 128 recorded answers, checking that the amount and currency come from the message stopped 13 of its 62 wrong answers and no right ones; the 49 that got through had a wrong category or urgency. Tree of thoughts lets steps branch: score several next steps, keep the best few.",
    ],
    tryIt: "Run ticket x6 through the chain with qwen2.5-coder:1.5b doing step 1, and see what step 2 would be told.",
    keyTakeaway: "Give each prompt one job, pass on checked values, and measure what the checks between steps let through.",
    callout: "P(chain right) = p₁ · p₂ · … · pₙ, unless a check stops the errors",
    view: "chain-run",
  },
  {
    id: "evaluate-prompts",
    deep: true,
    title: "Evaluating prompts: error bars and fair comparisons",
    summary: "Put error bars on accuracy, compare two prompts query by query, see what picking the best of many costs, and work out how many queries a test needs.",
    body: [
      "Accuracy on 400 queries is an estimate: about ±3 points near 88%. gemma4:12b's nine best prompts score 343 to 358 and every interval reaches into the best one's. Compared **query by query**, only the queries where two prompts disagree count: 20 examples gave qwen2.5-coder:1.5b 61 queries and cost it 45, which McNemar's test puts at p = 0.145.",
      "The best of many prompts flatters itself: chosen on 200 queries, gemma's winner scored 1.4 points lower on the other 200. Equivalent wordings set the noise floor: five category orders moved qwen from 58.3% to 71.8%.",
    ],
    tryIt: "Compare qwen2.5-coder:1.5b's letters and fewshot prompts query by query, then gemma4:12b's reversed and shuffle1 prompts, whose error bars overlap.",
    keyTakeaway: "Report n and an interval, compare on the same queries with a paired test, choose on development data and report on held-out data, and size the test before running it.",
    callout: "McNemar: p = 2 · P(X ≤ min(b, c)), X ~ Binomial(b + c, ½)",
    view: "eval-ranks",
  },
];
