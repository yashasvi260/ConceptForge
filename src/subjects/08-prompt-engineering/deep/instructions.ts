import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const instructions: DeepLesson = {
  why: [
    "Lesson 1 took Module 06's prompts apart. This lesson changes them, one thing at a time, and measures each change on the same 400 BANKING77 test queries with both models at temperature 0. First we make the prompt more or less specific: a bare request, then a format line and an output indicator, then a description for each category. Then we leave the words alone and move them: the categories in five different orders, and the message placed before the instructions instead of after. Last, we give the model a way out, \"if the message fits none of the categories, answer none\", and test it on 201 messages from intents outside our ten.",
    "Two habits come out of it. Parse the answer the model actually gave, not the one you asked for: a lenient parser recovers 22 of qwen's right answers that an exact match throws away. And measure a prompt in more than one arrangement before trusting a difference. With the same words in five label orders, qwen2.5-coder:1.5b scored anywhere from 58.3% to 71.8%. Module 06's order happened to be its best.",
    "Every run here was recorded once, at temperature 0, on Ollama 0.40.19. Re-running Module 06's two prompts reproduced all 1,600 of its answers character for character, so the differences below come from the prompts, not from sampling.",
  ],
  worked: [
    { kind: "text", text: "Three prompts, from vague to specific. \"Bare\" names the task and the categories and nothing else; \"names\" adds an instruction, a format line and \"Category:\"; \"descriptions\" adds a sentence per category. \"Right, exact\" counts answers that are exactly the right category; \"right, parsed\" reads the category out of whatever came back:" },
    {
      kind: "table",
      caption: "From vague to specific (400 test queries)",
      columns: ["model", "prompt", "prompt tokens", "answer is only a category", "right, exact", "right, parsed", "output tokens"],
      rows: [
        ["gemma4:12b", "bare", 75.4, 392, 267, 271, 5.17],
        ["gemma4:12b", "names", 105.4, 400, 300, 300, 3.72],
        ["gemma4:12b", "descriptions", 221.4, 400, 353, 353, 3.59],
        ["qwen2.5-coder:1.5b", "bare", 82.1, 349, 117, 139, 6.07],
        ["qwen2.5-coder:1.5b", "names", 109.2, 399, 223, 223, 3.01],
        ["qwen2.5-coder:1.5b", "descriptions", 212.2, 400, 287, 287, 3.06],
      ],
      source: "worked/instructions.py",
    },
    { kind: "text", text: "Next, the descriptions prompt with nothing changed but the order of its categories (reversed, and three seeded shuffles), or the message moved to the top. Each row is compared with the original order, query by query:" },
    {
      kind: "table",
      caption: "The same words in another order (400 test queries; changes against the original order)",
      columns: ["model", "prompt", "accuracy", "answers changed", "became right", "became wrong"],
      rows: [
        ["gemma4:12b", "original order", "88.3%", 0, 0, 0],
        ["gemma4:12b", "reversed", "86.0%", 30, 8, 17],
        ["gemma4:12b", "shuffle1", "89.5%", 26, 13, 8],
        ["gemma4:12b", "shuffle2", "89.0%", 15, 7, 4],
        ["gemma4:12b", "shuffle3", "88.0%", 28, 11, 12],
        ["gemma4:12b", "message-first", "85.8%", 36, 10, 20],
        ["qwen2.5-coder:1.5b", "original order", "71.8%", 0, 0, 0],
        ["qwen2.5-coder:1.5b", "reversed", "63.0%", 92, 20, 55],
        ["qwen2.5-coder:1.5b", "shuffle1", "66.5%", 94, 28, 49],
        ["qwen2.5-coder:1.5b", "shuffle2", "58.3%", 92, 8, 62],
        ["qwen2.5-coder:1.5b", "shuffle3", "65.0%", 87, 19, 46],
        ["qwen2.5-coder:1.5b", "message-first", "67.5%", 99, 33, 50],
      ],
      source: "worked/instructions.py",
    },
    { kind: "text", text: "The five orders side by side, query by query:" },
    {
      kind: "table",
      caption: "Five label orders, query by query (400 test queries)",
      columns: ["model", "lowest accuracy", "highest accuracy", "all five agree", "right in all five", "right in at least one"],
      rows: [
        ["gemma4:12b", "86.0%", "89.5%", 354, 330, 371],
        ["qwen2.5-coder:1.5b", "58.3%", "71.8%", 243, 191, 326],
      ],
      source: "worked/instructions.py",
    },
    { kind: "text", text: "Finally, the guard: the descriptions prompt plus \"If the message fits none of the categories, answer none.\", run on the 400 test queries and on 201 queries from the 67 intents Module 06 left out (3 from each):" },
    {
      kind: "table",
      caption: "A way out: the none guard (400 in-scope and 201 out-of-scope queries)",
      columns: ["model", "prompt", "in scope: right", "in scope: answered none", "in scope: answers changed", "out of scope: answered none", "out of scope: given a category"],
      rows: [
        ["gemma4:12b", "descriptions", "88.3%", 0, 0, "0 of 201", 201],
        ["gemma4:12b", "guard", "87.5%", 5, 9, "130 of 201", 71],
        ["qwen2.5-coder:1.5b", "descriptions", "71.8%", 0, 0, "0 of 201", 192],
        ["qwen2.5-coder:1.5b", "guard", "67.5%", 2, 36, "40 of 201", 156],
      ],
      source: "worked/instructions.py",
    },
  ],
  concept: [
    {
      heading: "Say what you want, and what the answer looks like",
      paragraphs: [
        "The bare prompt is what people often write first: \"Classify this bank customer's message into one of these categories: arrival, delivery_time, …\" followed by the message. It says nothing about the shape of the answer and doesn't mark where the message starts. gemma4:12b still answered with a category alone 392 times out of 400. qwen2.5-coder:1.5b answered with more than a category 51 times, mostly sentences such as `The bank customer's message is classified as \"unknown_payment\".`, and it answered unknown_payment for 222 of the 400 queries, which have 40 of each category.",
        "The missing label caused gemma's 8 other answers. All 8 messages were questions, such as \"What is a pending payment?\", and with nothing to mark the last line as data, gemma read them as part of the request. Six times it asked for the message to classify (\"Please provide the customer's message!\"), and three of those six went on to explain what a pending payment is; the other two answers gave a category with a commentary.",
        "The names prompt fixes both: an instruction (\"Choose exactly one category for the message.\"), a format line (\"Answer with the category name only.\"), the message after \"Message:\", and \"Category:\" as the output indicator. Every gemma answer and all but one of qwen's became a category alone, and accuracy rose from 271 to 300 right for gemma and from 139 to 223 for qwen. A one-sentence description per category added 53 more right answers for gemma and 64 for qwen, for 116 and 103 more prompt tokens.",
      ],
      mistake: "Pasting the data straight after the instruction. When the data looks like an instruction, a question or a request, the model may answer it instead of processing it. Label it (\"Message:\"), or wrap it in tags, and say what to do with it.",
      lab: { view: "instructions-specific", label: "From vague to specific", task: "Pick qwen2.5-coder:1.5b and the bare prompt. Step through the queries until you find a full-sentence answer, then switch the parser to exact match: how many right answers disappear?" },
    },
    {
      heading: "Read the answer you got",
      paragraphs: [
        "A format line makes stray text rarer, never impossible: qwen still answered \"pending\" once to the names prompt, and \"broken_card\" and \"pending_card\" in a shuffled order. Whatever reads the model's output decides what counts as right, so write the parser as carefully as the prompt.",
        "The parser in this lesson lowercases the answer, accepts a space where a category has an underscore, matches categories only as whole words, and returns the one mentioned first. With it, qwen's bare prompt gets 139 right instead of the 117 an exact match finds; gemma's gets 271 instead of 267. Whole words matter: an out-of-scope answer such as `declined_cash_withdrawal` must not count as declined. Order matters too: \"unknown_payment, not declined\" names unknown_payment.",
        "The parser can still be fooled. One of gemma's requests for the message went on to list all ten categories, \"(e.g., arrival, delivery_time, …)\", and the first one mentioned, arrival, became its answer. Three other requests for the message count as right, because the explanation that followed named the right category. Anything the parser can't read should go to a separate count, here \"answer is only a category\" and the unparsed answers, never quietly into wrong.",
      ],
      formula: {
        expr: "accuracy = right / queries, where right = |{i : parse(answerᵢ) = labelᵢ}|",
        symbols: [{ sym: "parse", meaning: "the category named first in the answer, as a whole word; None if there is none" }],
        example: "qwen2.5-coder:1.5b, bare prompt: 117 answers are exactly right, 22 more name the right category in a sentence, so 139 / 400 = 34.8%.",
      },
      mistake: "Scoring with exact string match and calling the rest \"wrong\". A prompt that makes answers chattier then looks less accurate than it is. Report two numbers: how often the answer had the requested format, and how often the category in it was right.",
      lab: { view: "instructions-specific", label: "From vague to specific", task: "Switch between the exact and the lenient parser for both models and all three prompts. Which prompts does the parser change at all?" },
    },
    {
      heading: "Order and position",
      paragraphs: [
        "Moving the same words changes answers. Five orders of the ten categories put gemma between 86.0% and 89.5% and changed 15 to 30 of its 400 answers each time. qwen moved between 58.3% and 71.8%, with 87 to 94 answers changing per order. In all five orders qwen agreed with itself on 243 queries; 326 queries were answered right at least once, but only 191 every time.",
        "These shifts aren't a preference for the first or last category in the list. Over the five orders gemma picked each list position between 9.0% and 11.4% of the time. qwen's choices followed the categories, not their positions: it answered delivery_time between 87 and 109 times in every order, although only 40 queries are about delivery time. Studies of multiple-choice questions find the same instability, with performance gaps of about 13% to 75% across benchmarks when the options are reordered; small differences in formatting can move results as much.",
        "Moving the message from the bottom to the top changed 36 of gemma's answers (10 became right, 20 wrong) and 99 of qwen's. It also breaks prefix caching, as lesson 1 showed: the first tokens now change with every request.",
        "This changes what a single comparison can tell you. Module 06's descriptions prompt beat the names prompt by 16 points for qwen. Module 06's order was the best of our five; with the categories shuffled, qwen's descriptions prompt scored between 58.3% and 66.5%, 2.5 to 10.7 points above names (55.8%, one order recorded). The gain is real, but smaller than one run suggested.",
      ],
      mistake: "Comparing two prompts with one arrangement each and crediting the difference to the change you made. Run the prompt in several orders (of categories, of examples, of sections) and report the range; a difference smaller than that range tells you little. Lesson 9 makes this a test.",
      lab: { view: "instructions-order", label: "Same words, another order", task: "Pick qwen2.5-coder:1.5b and step through the five orders. Watch the delivery_time bar and the list position of each category: which moves with the order?" },
    },
    {
      heading: "A way out for messages that fit nothing",
      paragraphs: [
        "A classifier told to choose exactly one category will choose one, whatever arrives. The descriptions prompt gave a category to all 201 of gemma's out-of-scope queries, such as \"I am only 17. Can I make an account?\" (unknown_payment), and to 192 of qwen's (qwen invented 9 more, like change_pin). A wrong label is worse than no label: it sends the customer to the wrong team with confidence.",
        "One sentence, \"If the message fits none of the categories, answer none.\", made gemma answer none for 130 of the 201 and cost it 3 in-scope answers (88.3% to 87.5%). What slipped through was close to our ten: gemma caught all three queries for 33 of the 67 intents and none for 15, among them virtual_card_not_working, transfer_timing and pending_top_up. qwen answered none only 40 times out of 201, and the added sentence changed 36 of its in-scope answers, although only 2 of those were none: 4.3 points lost for little gained.",
        "So a guard is a change like any other: test it on the messages it is meant to catch, not only on the ones it should leave alone. Without out-of-scope queries in the test set, the guard looks like a small loss and nothing else.",
      ],
      mistake: "Adding \"if unsure, say so\" and testing only on in-scope data. You'll see the small cost and none of the benefit, or miss that the model ignores the guard. Put examples of what should be refused into the test set.",
      lab: { view: "instructions-guard", label: "The none guard", task: "Switch the guard on for gemma4:12b and sort the out-of-scope intents by how many slipped through. What do the worst ones have in common with our ten categories?" },
    },
  ],
  guided: "Before opening **From vague to specific**, guess how many of qwen's 400 bare-prompt answers are a category name alone. Before **Same words, another order**, guess whether reversing the list will move accuracy by more or less than 2 points for each model.",
  build: {
    id: "m08-instructions",
    title: "Build the prompts, parse the answers, compare the runs",
    packages: [],
    data: "m08",
    parts: [
      part("instructions", "p1", "Build Module 06's classification prompt with options for descriptions, category order, message position and the none guard, matching every recorded prompt character for character.", ["`order` lists label indices: `\"\\n\".join(f\"- {labels[i]}: {descriptions[i]}\" for i in order)`.", "The guard goes before the format line; with `message_first`, \"Message: …\" comes first and \"Category:\" stays last."]),
      part("instructions", "p2", "Write a lenient parser: the category an answer names first, as a whole word, ignoring case and spaces for underscores.", ["`label.replace(\"_\", \"[_ ]\")` matches either; `(?<![a-z_])` and `(?![a-z_])` keep it a whole word.", "Collect `(match.start(), label)` for every label found and return the label of the smallest."]),
      part("instructions", "p3", "Compare runs query by query: answers changed, gained and lost between two prompts, and agreement across label orders.", ["`zip(*runs)` turns a list of runs into each query's answers across runs.", "`len(set(answers)) == 1` means all runs agree on that query."]),
    ],
  },
  local: [],
  checks: [
    { id: "m08-in-parse", prompt: "qwen answers \"The bank customer's message is classified as \\\"declined\\\".\" and the right category is declined. How should a scorer count it?", options: ["Wrong: it isn't the category name alone", "Right category, wrong format: count it as right and also report how often the format was followed", "Unparsable: drop it from the test set", "Right, and the format line can be removed"], correctIndex: 1, explanation: "An exact match would call it wrong and make the prompt look worse than it is. Parse the category out and report format compliance as its own number: 349 of qwen's 400 bare answers were a category alone, and 139 named the right one." },
    { id: "m08-in-order", prompt: "Prompt B beats prompt A by 6 points on qwen2.5-coder:1.5b, each run once with one category order. What should you do before adopting B?", options: ["Nothing: 6 points on 400 queries is a clear win", "Run both in several orders: the same prompt's accuracy moved 13.5 points across five orders of its categories", "Switch to temperature 1 so the runs average out", "Reverse B's order to check it still wins"], correctIndex: 1, explanation: "qwen's descriptions prompt scored 58.3% to 71.8% depending only on category order. A 6-point gap measured in one order each can come from the arrangement, not the change." },
    { id: "m08-in-guard", prompt: "You add \"If the message fits none of the categories, answer none.\" and in-scope accuracy drops from 88.3% to 87.5%. Is the guard a bad idea?", options: ["Yes: accuracy fell", "You can't tell without out-of-scope queries: on 201 of them gemma4:12b answered none 130 times instead of never", "No: guards never cost accuracy", "Yes: models ignore such sentences"], correctIndex: 1, explanation: "The guard's benefit only shows on messages it should catch. gemma paid 3 in-scope answers to stop 130 confident wrong labels; qwen paid 17 for 40, a different trade." },
  ],
  oneSentence: "Say what to do, mark the data, define the answer's format and write a parser for the answers you actually get; then measure every change in more than one arrangement, and test a guard on the messages it should catch.",
  deeper: [
    { label: "Pezeshkpour & Hruschka 2023, Sensitivity to the order of options", url: "https://arxiv.org/abs/2308.11483", adds: "Reordering multiple-choice options opens performance gaps of about 13% to 75% across benchmarks, and why." },
    { label: "Sclar et al. 2024, Sensitivity to prompt formatting (ICLR)", url: "https://arxiv.org/abs/2310.11324", adds: "Formatting alone moves accuracy by up to 76 points; the paper argues for reporting a range over plausible formats." },
    { label: "Anthropic, Prompting best practices", url: "https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices", adds: "Clear, explicit instructions, and tags to separate instructions, context and inputs." },
  ],
};
