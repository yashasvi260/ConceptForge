import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const chaining: DeepLesson = {
  why: [
    "A support ticket needs two things: fields a system can route on, and a reply a customer can read. One prompt can try to do both, but then one answer carries two jobs, and when it goes wrong you can't tell which job failed. A chain splits the work: step 1 extracts the fields, step 2 writes the reply from them. Each step has one job, a prompt you can test on its own and an output you can check before it goes any further.",
    "The checks between the steps are where a chain earns its keep, and where it can fail quietly: whatever step 1 gets wrong, step 2 builds on with the same confidence. In this lesson you'll wire the module's recorded chain together exactly as it ran, write the checks that stop a bad answer before step 2, run them on every recorded extraction answer to see what they catch and what they let through, and then let the steps branch: score several next steps and keep the best, the idea behind tree of thoughts.",
    "No model was run for this lesson. The chain was recorded from gemma4:12b; qwen2.5-coder:1.5b answered the same step-1 prompt. The search runs on rules, and the tree-of-thought results with a model are cited from the paper.",
  ],
  worked: [
    { kind: "text", text: "The recorded chain, gemma4:12b at temperature 0. Step 1 is the extraction prompt with a system role, two examples and the schema. Its answer is read into values and checked; step 2's prompt is the template filled with the message and step 1's JSON, and its reply is checked too:" },
    {
      kind: "table",
      caption: "The chain on gemma4:12b, ticket by ticket: step 1 extracts, the checks run, step 2 writes the reply",
      columns: ["ticket", "step 1 fields right (of 4)", "checks after step 1", "step 2 prompt rebuilt exactly", "checks on the reply", "step 1 tokens in / out", "step 2 tokens in / out", "both steps (ms)"],
      rows: [
        ["x1", 4, "none", "yes", "none", "287 / 20", "111 / 44", 660],
        ["x2", 4, "none", "yes", "none", "282 / 22", "108 / 45", 494],
        ["x3", 4, "none", "yes", "none", "275 / 18", "97 / 42", 492],
        ["x4", 4, "none", "yes", "none", "273 / 19", "96 / 39", 462],
        ["x5", 4, "none", "yes", "none", "272 / 18", "94 / 31", 401],
        ["x6", 4, "none", "yes", "none", "280 / 21", "105 / 47", 563],
        ["x7", 4, "none", "yes", "none", "277 / 21", "102 / 43", 514],
        ["x8", 4, "none", "yes", "none", "274 / 20", "98 / 37", 445],
      ],
      source: "worked/chaining.py",
    },
    { kind: "text", text: "The same checks on every recorded temperature-0 extraction answer: 16 prompt variants × 8 tickets per model. An answer counts as wrong if any of its four fields is. The second row per model also stops answers whose three samples at temperature 0.8 don't all agree with it (lesson 7):" },
    {
      kind: "table",
      caption: "Checks after step 1 on every temperature-0 answer (16 prompts × 8 tickets per model)",
      columns: ["model", "stop when", "answers", "wrong", "wrong, stopped", "right, stopped", "wrong, passed on"],
      rows: [
        ["gemma4:12b", "checks", 128, 0, 0, 0, 0],
        ["gemma4:12b", "checks, or samples disagree", 128, 0, 0, 0, 0],
        ["qwen2.5-coder:1.5b", "checks", 128, 62, 13, 0, 49],
        ["qwen2.5-coder:1.5b", "checks, or samples disagree", 128, 62, 62, 46, 0],
      ],
      source: "worked/chaining.py",
    },
    {
      kind: "table",
      caption: "Fields wrong in the qwen2.5-coder:1.5b answers the checks let through",
      columns: ["field", "answers"],
      rows: [["category", 33], ["amount", 0], ["currency", 0], ["urgent", 20]],
      source: "worked/chaining.py",
    },
    { kind: "text", text: "Branching steps: the game of 24 (make 24 from four numbers with +, −, × and ÷) solved in three steps, each replacing two numbers by one. After each step every new state is scored and only the best b are kept. The scorer is a rule standing in for a model's judgement:" },
    {
      kind: "table",
      caption: "Keeping the b best states per step, on the 1,362 sets of four numbers from 1 to 13 (of 1,820) that can make 24",
      columns: ["b (states kept)", "solved", "share", "states scored per puzzle"],
      rows: [[1, 457, "33.6%", "47.3"], [2, 679, "49.9%", "67.3"], [3, 830, "60.9%", "86.3"], [5, 1021, "75.0%", "120.2"], [10, 1195, "87.7%", "189.9"]],
      source: "worked/chaining-search.py",
    },
  ],
  concept: [
    {
      heading: "One prompt, one job",
      paragraphs: [
        "A chain is several prompts where the output of one becomes part of the next prompt. Here step 1 turns a ticket into four fields, and step 2's prompt is a template with two slots: the customer's message and step 1's JSON. Each step's prompt is shorter and has a single job. gemma4:12b's step 1 read about 280 tokens and wrote about 20; step 2 read about 100 and wrote about 40.",
        "Splitting the work pays off in three ways. Each step can be tested on its own, with its own labelled examples. The output between the steps is data that other systems can use: the category can route the ticket before any reply is written. And when something goes wrong, you can see which step it went wrong in. Wu et al. (CHI 2022) built an editor for chains like this, and in their 20-person study users got better results and understood and controlled the model better than with a single prompt. Some debugged by \"unit-testing\" single steps.",
        "What step 2 receives matters. The recording pasted step 1's text in as written. That worked because, with this prompt, gemma wrote bare JSON for all eight tickets. With the module's other prompts, both models often wrapped the JSON in a code fence (gemma 49 times, qwen 56, of 128 answers each), wrote reasoning before it, and qwen twice wrote the string \"NULL\" for a currency. Read step 1's answer into values, check them, and write them back as JSON. Then step 2 always gets the same clean shape, whichever model or prompt did step 1.",
      ],
      mistake: "Building the next prompt with chained string replaces: prompt.replace(\"{ticket}\", message).replace(\"{json}\", data). If the customer's message contains \"{json}\", the second replace fills it in, so text from one slot changes another. Fill every slot in one pass, refuse a template whose slots and values don't match, and pass on values you have read and checked, not raw output.",
      lab: { view: "chain-run", label: "Extract, check, reply", task: "With gemma4:12b doing step 1, find step 1's values in step 2's prompt for ticket x7. Then switch step 1 to qwen2.5-coder:1.5b: which tickets still get gemma's recorded reply, and why?" },
    },
    {
      heading: "Errors flow downstream",
      paragraphs: [
        "Step 2 has no way to know that step 1 was wrong. Its prompt says \"Do not invent details\", and it won't: it will faithfully use the details it was given. qwen2.5-coder:1.5b answered the chain's step-1 prompt wrongly on 4 of the 8 tickets. On x6, an invoice payment that failed, it chose account instead of transfer. A reply written from that answer would talk about the customer's account, in the same calm, confident tone as a right one.",
        "Errors also multiply. If every step must be right for the result to be right, and each is right 90% of the time, two steps are right 81% of the time and five steps 59%. Each step added to a chain is another chance to fail, unless something between the steps catches the failures.",
      ],
      lab: { view: "chain-run", label: "Extract, check, reply", task: "Switch step 1 to qwen2.5-coder:1.5b and open x6, then x3. What would step 2 be told about x6? What happens to x3?" },
    },
    {
      heading: "Check between the steps",
      paragraphs: [
        "A check between steps is ordinary code: cheap, deterministic, and testable. The checks here ask whether the answer can be read at all, and whether its amount and currency come from the message. If the message names a currency (\"pounds\", \"$\", \"EUR\"), the amount must be one of the numbers it writes, in digits or in words like \"two thousand five hundred\". If it names none, both must be null. An answer that fails a check goes to a person instead of to step 2.",
        "On all 128 of gemma4:12b's recorded temperature-0 answers, the checks stopped nothing, and nothing needed stopping. On qwen2.5-coder:1.5b's they stopped 13 answers, all wrong: a 20 USD on a ticket that mentions no money, a currency missing next to \"$1,850\", the string \"NULL\". They stopped no right answer. But qwen gave 62 wrong answers, and 49 got through. Every one of the 49 had the amount and currency right; the errors were in category (33) and urgency (20). Those values are allowed and plausible, and no rule about the message's text can tell that account should have been transfer.",
        "Errors of judgement need a check of a different kind. Lesson 7's agreement is one: stop an answer when its samples at temperature 0.8 don't all agree with it. Together with the checks it stopped all 62 of qwen's wrong answers, and 46 right ones with them, so a person would read 108 of the 128. The last step needs checks too: gemma's eight replies each repeat the amount, add no number the message doesn't have, and are two sentences long, as the prompt asked.",
      ],
      mistake: "Trusting checks because they never stop a good answer. Checks that stop nothing right can still let most wrong answers through: these caught 13 of 62. Before relying on a gate, run it on labelled answers and count both what it stops and what it lets through, field by field.",
      lab: { view: "chain-gate", label: "What the checks stop", task: "With qwen2.5-coder:1.5b, read which fields are wrong in the answers that get through. Then turn on the agreement check: how many right answers does a person now read for nothing?" },
    },
    {
      heading: "Let the steps branch",
      paragraphs: [
        "A chain takes one path: one answer per step. Tree of thoughts (Yao et al. 2023) lets each step branch. The model proposes several possible next steps, the model is asked to judge each partial solution (for the game of 24: \"sure\", \"maybe\" or \"impossible\" to reach 24), and only the b most promising are carried on. It is a search, with the model both proposing the steps and scoring them.",
        "The search in this lesson keeps that shape but replaces the model with rules. Every possible step is proposed, and the scorer knows for sure when two numbers are left. With three left it only guesses: the closer a number is to 24, the better. With b = 1 the search follows the scorer's single best guess. It solved 457 of the 1,362 puzzles (33.6%). Keeping 5 states per step solved 1,021 (75.0%), and 10 solved 1,195 (87.7%). On 1 2 4 7, b = 1 keeps 4 × 7 = 28, the number nearest 24, and never gets back; b = 3 also keeps 4 + 7 = 11, which leads to 2 × (1 + 11) = 24.",
        "In the paper, GPT-4 solved 4.0% of 100 hard games of 24 with chain-of-thought prompting and 9.0% with a vote over 100 such answers (lesson 7). Tree of thoughts solved 45% keeping one state per step and 74% keeping five.",
      ],
      mistake: "Pruning with a scorer you haven't tested. Whatever the scorer ranks low is gone for good, however right it was. Here 3 3 8 8 can only be solved through 8 ÷ 3, a number far from 24, so the search needs b = 11 to keep it. Check the scorer's rankings on cases with known answers before letting it prune.",
      lab: { view: "chain-search", label: "Branch, score, keep the best", task: "Keep 1 2 4 7 and move b from 1 to 3: which state does step 1 keep at b = 1, and why does it lead nowhere? Then try 3 3 8 8 at b = 10." },
    },
    {
      heading: "What a chain costs",
      paragraphs: [
        "Every step is a model call. gemma's two-step chain took 401 to 660 ms per ticket on our machine, and step 2 had to read the message again. A search pays for every state it scores: 47 per puzzle at b = 1, 120 at b = 5, 190 at b = 10. Each would be a model call in tree of thoughts. The paper's tree-of-thought runs used about 5,500 generated tokens per game, nearly as many as 100 chain-of-thought answers (6,700), and solved 74% of games. The 100 chain-of-thought answers solved 49%, even counting a game as solved when any one of them was right.",
        "So split a task when its steps can be checked, or when their outputs are useful on their own. Branch only when a wrong early step is hard to recover from and a partial solution can be scored. A task that one prompt does well, with an output you can check, gains nothing from more calls.",
      ],
      lab: { view: "chain-search", label: "Branch, score, keep the best", task: "Turn on \"Run every one of the 1,362 puzzles\". How many more states per puzzle does b = 10 score than b = 5, and how many more puzzles does it solve?" },
    },
  ],
  guided: "Before opening **What the checks stop**, guess what share of qwen2.5-coder:1.5b's 62 wrong answers a check on the amount and currency will stop. Before **Branch, score, keep the best**, guess how many of the 1,362 puzzles a search that always follows its single best guess will solve.",
  build: {
    id: "m08-chaining",
    title: "Wire the recorded chain together, check each step's output, and search with a scorer",
    packages: [],
    data: "m08",
    parts: [
      part("chaining", "p1", "Fill step 2's template in one pass, and pass on step 1's values written back as compact JSON. Your prompts must equal the recorded ones.", ["`re.sub(r\"\\{(\\w+)\\}\", lambda m: str(values[m.group(1)]), template)` fills every slot in one pass.", "`json.dumps(dict(zip(FIELDS, x)), separators=(\",\", \":\"))` writes JSON without spaces, keys in the schema's order."]),
      part("chaining", "p2", "Check step 1's answer before step 2: can it be read, and are its amount and currency in the message?", ["`(x[1] not in numbers(message)) if named else (x[1] is not None)`: with a currency named, the amount must be one of the message's numbers; with none, it must be null.", "`numbers()` returns floats and ints; `300 in {300.0}` is True in Python."]),
      part("chaining", "p3", "Check step 2's reply, then run the whole chain, sending any answer or reply that fails to a person.", ["`re.split(r\"(?<=[.!?])\\s+\", reply.strip())` splits after a full stop, ! or ?.", "Return as soon as step 1's checks fail, so step 2 never runs on a stopped answer."]),
      part("chaining", "p4", "Write the scorer and a search that keeps the b best states after each of the three steps.", ["`seen.setdefault(key, (n, path + (step,)))` keeps the first path to each state.", "`sorted(seen.values(), key=lambda c: -value(c[0]))[:b]`: Python's sort keeps equal scores in the order they were found."]),
    ],
  },
  local: [],
  checks: [
    { id: "m08-chain-pass", prompt: "Step 1 answered with JSON inside a code fence, after a paragraph of reasoning. What should step 2's prompt get?", options: ["Step 1's text exactly as written", "The values read out of it, checked, and written back as JSON", "Step 1's prompt and its answer", "Only the category"], correctIndex: 1, explanation: "Read the answer into values, check them, and write them back. Step 2 then gets the same clean shape whatever step 1 wrote around its JSON, and a value that fails a check never reaches it." },
    { id: "m08-chain-gate", prompt: "Checks on amount and currency stopped 13 of qwen2.5-coder:1.5b's 62 wrong answers and no right ones. What does this tell you?", options: ["The checks are enough: they never stop a right answer", "They catch made-up values but not errors of judgement: the 49 that got through had a wrong category or urgency", "The checks are broken", "qwen should get more examples"], correctIndex: 1, explanation: "Every answer that got through had its amount and currency right. Category and urgency need another kind of check, such as agreement between samples (all 62 stopped, along with 46 right answers) or a person." },
    { id: "m08-chain-tot", prompt: "How does tree of thoughts differ from a chain of prompts?", options: ["It uses a bigger model", "At each step it proposes several next steps, scores them, and keeps only the best few", "It samples one answer many times and votes", "It removes the need to check outputs"], correctIndex: 1, explanation: "It is a search: the model proposes the branches and scores them, and the b best go on. In the paper it took GPT-4 from 4% to 74% on hard games of 24, at about 5,500 generated tokens per game." },
  ],
  oneSentence: "A chain splits a task into prompts that each do one job, passing checked values from one step to the next; checks between the steps catch the errors rules can see, such as values not in the message, but not errors of judgement, and letting steps branch under a scorer (tree of thoughts) trades many more model calls for a wider search.",
  deeper: [
    { label: "Wu et al. 2022, AI Chains: transparent and controllable human-AI interaction by chaining large language model prompts", url: "https://arxiv.org/abs/2110.01691", adds: "A set of primitive steps for building chains, an editor for running and changing them, and a 20-person study of how people built and debugged chains." },
    { label: "Yao et al. 2023, Tree of thoughts: deliberate problem solving with large language models", url: "https://arxiv.org/abs/2305.10601", adds: "The propose and score prompts, breadth-first and depth-first search, and results on the game of 24, creative writing and crosswords, with the cost in tokens." },
  ],
};
