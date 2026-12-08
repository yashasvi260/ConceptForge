import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const cot: DeepLesson = {
  why: [
    "A model spends the same amount of computation on every token it writes. Ask it for the answer to a three-step word problem straight away, and it has to do all three steps inside the computation for one or two tokens. Ask it to write the steps first, and each partial result goes into the text, where every later token can read it. That's chain-of-thought prompting: get the model to reason in writing before it answers. You can show it worked examples whose answers reason first (few-shot CoT, Wei et al. 2022), or add one sentence such as \"Let's think step by step\" (zero-shot CoT, Kojima et al. 2022).",
    "Reasoning also changes the work around the model. The answer is now somewhere in a paragraph, and your code has to find it. The paragraph has steps you can check. And every reasoning token costs time. In this lesson you'll build the prompts, the answer reader and a step checker on 200 GSM8K maths problems and the solutions people wrote for them. Then you'll compare direct and reasoning-first answers on this module's recorded extraction tickets.",
    "No model was run for this lesson, and no model answered the GSM8K problems in this course. How much reasoning helps on maths is cited from the papers. What it did on the tickets is measured from the recordings.",
  ],
  worked: [
    { kind: "text", text: "GSM8K (Cobbe et al. 2021) is a set of grade-school maths word problems, each with a solution written by a person, one calculation per line, and a final number. This module uses 200 of its test problems. Their reference solutions are what good reasoning looks like:" },
    {
      kind: "table",
      caption: "Lines of reasoning in the 200 GSM8K reference solutions",
      columns: ["lines of reasoning", "problems"],
      rows: [[2, 50], [3, 67], [4, 43], [5, 23], [6, 11], [7, 3], [8, 3]],
      source: "worked/cot.py",
    },
    { kind: "text", text: "A program that scores reasoning needs the final number. Three ways to find it, tried on the reference solutions themselves, where the answer is known:" },
    {
      kind: "table",
      caption: "Reading the final answer out of the 200 reference solutions",
      columns: ["reader", "right (of 200)"],
      rows: [
        ["first number", 5],
        ["last number", 196],
        ["after \"The answer is\", with that line added", 200],
      ],
      source: "worked/cot.py",
    },
    {
      kind: "table",
      caption: "Checking the arithmetic in the 200 reference solutions",
      columns: ["\"=\" signs", "plain arithmetic, checked", "right", "wrong", "problems with a checked step"],
      rows: [[700, 545, 545, 0, 169]],
      source: "worked/cot.py",
    },
    { kind: "text", text: "Now the extraction tickets from lesson 5, without the schema. Each direct prompt has a reasoning-first twin that adds \"First think step by step about each field, then give the final JSON on the last line.\" Both were recorded for every ticket and sample, so the answers can be compared in pairs:" },
    {
      kind: "table",
      caption: "Reasoning first on the 8 extraction tickets: what it cost (128 answers per model and prompt)",
      columns: ["model", "prompt", "output tokens per answer", "median time per answer (ms)", "answers that went on after the JSON"],
      rows: [
        ["gemma4:12b", "direct", 31, "204.5", 0],
        ["gemma4:12b", "reasoning first", 125, "682.5", 0],
        ["qwen2.5-coder:1.5b", "direct", 33, "84.5", 0],
        ["qwen2.5-coder:1.5b", "reasoning first", 195, "437.5", 17],
      ],
      source: "worked/cot.py",
    },
    {
      kind: "table",
      caption: "Field by field: direct vs reasoning first, the same prompt, ticket and sample (128 pairs per field)",
      columns: ["model", "field", "right, direct", "right, reasoning first", "gained", "lost", "temperature 0 only (of 32)"],
      rows: [
        ["gemma4:12b", "category", 128, 128, 0, 0, "32 → 32"],
        ["gemma4:12b", "amount", 128, 128, 0, 0, "32 → 32"],
        ["gemma4:12b", "currency", 128, 128, 0, 0, "32 → 32"],
        ["gemma4:12b", "urgent", 128, 128, 0, 0, "32 → 32"],
        ["qwen2.5-coder:1.5b", "category", 81, 79, 20, 22, "23 → 23"],
        ["qwen2.5-coder:1.5b", "amount", 115, 105, 10, 20, "31 → 27"],
        ["qwen2.5-coder:1.5b", "currency", 111, 101, 10, 20, "30 → 26"],
        ["qwen2.5-coder:1.5b", "urgent", 110, 82, 10, 38, "29 → 20"],
      ],
      source: "worked/cot.py",
    },
  ],
  concept: [
    {
      heading: "Why writing the steps helps",
      paragraphs: [
        "Each token is one forward pass through the model, the same size every time (Module 03). Problem 1 in the lab asks what Christina spends on gift bags. It needs two multiplications, and the second depends on the first: 16 × .75 = 12 bags, then 12 × 2 = $24. Written out, the 12 is in the context when the second multiplication is done. GSM8K's reference solutions are written that way: 2 to 8 lines, one calculation per line.",
        "Wei et al. tested which part of the reasoning matters, with LaMDA 137B and PaLM 540B on GSM8K. Asking for the equation alone helped little: the problems were too hard to turn into one equation without words. Asking for a row of dots as long as the equation gives the model extra tokens but no reasoning, and it did about as well as no reasoning at all. Reasoning written after the answer did no better either. So the steps help because they come before the answer and say something, not because they take more tokens.",
      ],
      mistake: "Asking for the answer first and the explanation after (\"give the answer, then explain\"). The answer is fixed before any reasoning is written, so the explanation can only justify it; Wei et al.'s reasoning-after-answer prompts scored about the same as no reasoning. Put the reasoning first and the answer last: in the prompt's examples, in JSON fields (lesson 5), everywhere.",
      lab: { view: "cot-steps", label: "Reasoning, read and checked", task: "Read problem 1's reference solution. Which number in its first line does the second line need?" },
    },
    {
      heading: "Three ways to ask",
      paragraphs: [
        "Few-shot CoT puts worked examples in the prompt, each ending \"The answer is N.\" With 8 such examples, PaLM 540B went from 17.9% to 56.9% on GSM8K, and GPT-3 175B from 15.6% to 46.9% (Wei et al., Table 2). The lab's examples are 8 GSM8K training problems with their solutions. They make the prompt 3,100 characters long before the question; with answers only, the same examples take 1,744.",
        "Zero-shot CoT needs no examples, but it takes two requests. The first ends \"A: Let's think step by step.\", and the model writes its reasoning. The second repeats the first, adds that reasoning, and ends \"Therefore, the answer (arabic numerals) is\", so the model writes the number alone. With text-davinci-002, this raised accuracy on GSM8K from 10.4% to 40.7%, and on MultiArith from 17.7% to 78.7% (Kojima et al.).",
        "Some models now reason without being asked: they were trained to write a thinking section before the answer. gemma4:12b has such a mode (lesson 1 showed the `<|think|>` marker its template adds), and every recording in this course was made with it off. A thinking mode is chain-of-thought built into the model. The costs and the checks in this lesson apply to it too.",
      ],
      lab: { view: "cot-steps", label: "Reasoning, read and checked", task: "Switch the prompt between zero-shot, zero-shot CoT and the two 8-example prompts. Where does each one leave the model to continue, and what will it write first?" },
    },
    {
      heading: "Reading the answer out",
      paragraphs: [
        "A direct answer is the reply itself. With reasoning first, the answer is one number among many. Kojima et al. take the first number of the second request's reply, which contains little but the answer. Run on the reasoning itself, that rule is right for 5 of the 200 reference solutions, because reasoning starts with numbers from the question. The last number is right for 196. The four misses end with a number that isn't the answer: \"459 / 51 = 9 minutes for the lighthouse to blink 459 times\", \"4 + 4 = 8 years old 4 years from now\".",
        "The fix is a marker. Wei et al.'s examples end \"The answer is N.\", so the model learns to end its own answer the same way. Read the number after the marker, and fall back on the last number when there's none. With that line added, all 200 solutions are read right. JSON answers have the same problem, and lesson 5's last-block reader solves it: 17 of qwen2.5-coder:1.5b's reasoning-first answers went on writing after the JSON, although the prompt asked for the JSON on the last line.",
      ],
      mistake: "Reading numbers with a pattern that breaks at commas or ignores currency signs and decimal points: \"$1,200\" read as 1 and 200, \".75\" as 75. Remove $ and thousands separators before converting, keep the minus sign, and test the reader on text whose answers you know before trusting it on a model's.",
      lab: { view: "cot-steps", label: "Reasoning, read and checked", task: "Find a problem where the last number isn't the answer (problem 109 is one). Then add \"The answer is …\" at the end of the reasoning and watch the third reader." },
    },
    {
      heading: "Checking the steps",
      paragraphs: [
        "Reasoning gives you more to check than the answer. A step like \"16 x .75 = 12\" can be recomputed. GSM8K's authors went further: they marked the calculations in the training solutions, and at test time a calculator overrode what the model would have written after each \"=\" (Cobbe et al. 2021). Your checker finds every \"numbers and operators = number\" in a text and recomputes it. Of the 700 \"=\" signs in the 200 reference solutions, 545 are plain arithmetic, in 169 problems, and all 545 are right. The rest mix in units (\"24 feet/story * 3 stories = 72 feet\") or algebra, and a checker that tried to read those would be guessing.",
        "The percent sign shows why a checker needs rules. \"40%*$100,000 = $40,000\" reads % as a share, while \"45 + 21 + 28 = 94%\" adds percentage points. The checker accepts either reading. Settle rules like this on text people wrote, where every step is right, before you use the checker to catch a model's mistakes.",
        "A chain whose steps all check out still doesn't prove the model followed it. Turpin et al. (2023) wrote few-shot prompts in which the right option was always (A). The models then chose (A) and wrote reasoning that justified it without mentioning the pattern, and accuracy fell by as much as 36% across 13 tasks. Treat reasoning as part of the answer, to be checked, not as an account of how the answer was reached.",
      ],
      mistake: "Trusting an answer because its reasoning reads well. Small models especially write fluent steps that don't follow (Wei et al.). Check what can be checked, such as the arithmetic and whether the final number is the last step's result, and score answers on labelled data.",
      lab: { view: "cot-steps", label: "Reasoning, read and checked", task: "Change one result in problem 1's reasoning, say 12 x 2 = 26. Which checks catch it, and which reader still reports an answer?" },
    },
    {
      heading: "What it cost, and when it hurt",
      paragraphs: [
        "The module's extraction recordings asked both models for four fields, directly and with reasoning first. Reasoning first, gemma4:12b wrote 125 output tokens per answer instead of 31, and its median answer took 682.5 ms instead of 204.5 ms. It was right on all 512 fields either way. The tickets were easy enough to answer directly, so the reasoning bought nothing.",
        "qwen2.5-coder:1.5b wrote 5.8 times as many tokens (195 against 33) and got fewer fields right: 367 of 512 instead of 417. Compared pair by pair, with the same prompt, ticket and sample, urgent was lost 38 times and gained 10. On ticket x1 at temperature 0 the direct answer had all four fields right. Reasoning first, qwen wrote \"The customer is at home in Leeds, so they don't need help immediately\", answered urgent false, and filed the fraud under transfer. Fluent reasoning led it to wrong answers it hadn't given without it.",
        "That matches the papers. In Wei et al.'s results chain-of-thought helped only large models: the smaller GPT-3 models, 350M to 6.7B parameters, all scored lower with it on GSM8K (1.3B: 2.4% → 0.5%). Sprague et al. (ICLR 2025) reviewed over 100 papers and ran 20 datasets on 14 models. CoT helped mainly on maths and logic, with much smaller gains elsewhere. On MMLU, answering directly was about as accurate unless the question or the answer had an equals sign in it.",
      ],
      mistake: "Turning reasoning on everywhere. It multiplies output tokens and latency, and on a task the model already answers well directly, it can only add new ways to go wrong. Compare direct and reasoning prompts pair by pair on your own task, and keep reasoning where it pays.",
      lab: { view: "cot-tickets", label: "Direct or reasoning first", task: "With qwen2.5-coder:1.5b, turn on \"Only pairs where a field changed\" and read a few. Is the reasoning wrong where the answer goes wrong, or does the answer contradict its own reasoning?" },
    },
  ],
  guided: "Before opening **Reasoning, read and checked**, guess how many of the 200 reference solutions end with their answer as the last number. Before **Direct or reasoning first**, guess whether reasoning helped qwen2.5-coder:1.5b on the urgent field or hurt it.",
  build: {
    id: "m08-cot",
    title: "Ask for reasoning, read the answer out of it, check its steps, and compare it with answering directly",
    packages: [],
    data: "m08",
    parts: [
      part("cot", "p1", "Build the four prompts: zero-shot, zero-shot CoT and its answer-extraction prompt, and few-shot with or without worked solutions.", ["`f\"Q: {question}\\nA: Let's think step by step.\"`; the answer prompt starts with that, a space and `reasoning.strip()`.", "Build one block per example, `f\"Q: {e['question']}\\nA: {steps}The answer is {e['answer']}.\"`, where steps is the solution and a newline, or empty; join the blocks and the question with `\"\\n\\n\"`."]),
      part("cot", "p2", "Read numbers as written ($1,200, .75, 80%), and the answer: the first number, the last, or the one after \"The answer is\".", ["`s.replace(\"$\", \"\").replace(\",\", \"\").rstrip(\"%\")`, then `float`.", "`re.search(r\"answer is\\s*(-?\" + NUM + \")\", text, flags=re.I)`; if it finds nothing, return `last_number(text)`."]),
      part("cot", "p3", "Recompute every arithmetic step a text claims, with % read either as a share or as a plain number.", ["`re.sub(NUM, lambda m: repr(operand(m.group(), pct)), re.sub(\"[x×]\", \"*\", expr))` gives a Python expression to `eval`.", "A step is right if `abs(calc(left, pct) - operand(result, pct))` is tiny for `pct` True or False: use `any(...)`."]),
      part("cot", "p4", "Compare two prompts answer by answer (right in each, gained, lost) and by output tokens, on the recorded tickets.", ["`gained = sum(y and not x for x, y in zip(a, b))`; lost is the other way round.", "`times` is the mean of b's tokens divided by the mean of a's."]),
    ],
  },
  local: [],
  checks: [
    { id: "m08-cot-order", prompt: "Why ask a model for its reasoning before the answer, not after?", options: ["Answers after reasoning are shorter", "Each token can read what came before it, so reasoning written first can feed the answer; written after, it can only justify an answer already given", "Reasoning after the answer costs more tokens", "The order makes no difference"], correctIndex: 1, explanation: "Wei et al.'s reasoning-after-answer prompts scored about the same as no reasoning on GSM8K. Dots in place of reasoning didn't help either: what matters is steps that come first and say something." },
    { id: "m08-cot-read", prompt: "On the 200 GSM8K reference solutions, the last number is the answer for 196. What makes reading the answer reliable?", options: ["Take the first number instead", "Ask for a marked answer line, such as \"The answer is N.\", read the number after it, and fall back on the last number", "Take the largest number", "Ask the model to repeat its answer three times"], correctIndex: 1, explanation: "Reasoning can end on a number that isn't the answer (\"… = 9 minutes for the lighthouse to blink 459 times\"). With a marker line, all 200 were read right; few-shot CoT examples end that way so the model does too." },
    { id: "m08-cot-when", prompt: "Reasoning first, qwen2.5-coder:1.5b wrote 5.8 times as many tokens on the extraction tickets and lost the urgent field 38 times while gaining it 10. What should you conclude?", options: ["Chain-of-thought never works", "Reasoning helps where a task needs steps and a model large enough to take them; measure it pair by pair on your own task before paying for it", "Small models need longer reasoning", "Use temperature 0 and it will help"], correctIndex: 1, explanation: "Wei et al. found CoT helped only large models on GSM8K, and Sprague et al. found its gains mostly on maths and logic. On easy extraction, gemma gained nothing and qwen lost fields." },
  ],
  oneSentence: "Chain-of-thought puts the steps before the answer so later tokens can use them; it pays on multi-step problems with a large enough model, but it multiplies the output, needs a marked answer line to be read reliably, and its steps should be checked, not trusted.",
  deeper: [
    { label: "Wei et al. 2022, Chain-of-thought prompting elicits reasoning in large language models", url: "https://arxiv.org/abs/2201.11903", adds: "Few-shot CoT on arithmetic, commonsense and symbolic tasks, results for every model size (Table 2), and the ablations: equation only, dots only, reasoning after the answer." },
    { label: "Kojima et al. 2022, Large language models are zero-shot reasoners", url: "https://arxiv.org/abs/2205.11916", adds: "\"Let's think step by step\": the two-prompt pipeline, the answer-cleansing rules, and how the trigger sentence's wording changes accuracy." },
    { label: "Sprague et al. 2025, To CoT or not to CoT?", url: "https://arxiv.org/abs/2409.12183", adds: "A review of over 100 papers and new runs on 20 datasets and 14 models: where chain-of-thought helps (maths, logic) and where it barely does." },
  ],
};
