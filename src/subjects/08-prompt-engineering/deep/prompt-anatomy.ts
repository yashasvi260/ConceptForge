import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const promptAnatomy: DeepLesson = {
  why: [
    "Every lesson in this module changes a prompt and measures what happens. Before changing anything, look at what a prompt is by the time it reaches the model. You send a list of messages, each with a role: system, user or assistant. The model never sees that list. A **chat template** turns it into one string, wrapping each message in special tokens the model saw throughout its instruction tuning, and that string is all the model reads.",
    "Templates differ between model families, and they add more than you might expect. The same system and user message become 29 tokens for gemma4:12b and 24 for qwen2.5-coder:1.5b. Leave out the system message and Qwen's template writes one for you: \"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\" Module 06 sent each classification prompt as a single user message, so all 1,600 test prompts qwen answered there began with that sentence. We can tell because the token counts Ollama reported equal the Hugging Face templates' counts for all 3,200 prompts of both models.",
    "Inside your message, a prompt has parts: an instruction, context such as the list of categories, perhaps examples, the data, and an output indicator that marks where the answer starts. In this lesson you'll write both models' templates by hand and check them against the official ones character for character. Then you'll count what each part of Module 06's prompts costs in tokens.",
  ],
  worked: [
    { kind: "text", text: "First, the same few conversations through both templates. Each cell is the token count, and in brackets how many of those tokens the template added around the messages' own text:" },
    {
      kind: "table",
      caption: "One conversation, two templates: tokens in total (of which the template added)",
      columns: ["conversation", "gemma4:12b", "qwen2.5-coder:1.5b"],
      rows: [
        ["a system and a user message", "29 (18)", "24 (13)"],
        ["a user message only", "19 (13)", "35 (29)"],
        ["two turns, the first answered", "45 (28)", "40 (23)"],
        ["system and user, without the generation prompt", "22 (11)", "21 (10)"],
        ["a user message with spaces and a newline around it", "19 (11)", "36 (29)"],
        ["system and user, thinking switched on", "27 (16)", "—"],
        ["a user message only, thinking switched on", "22 (16)", "—"],
      ],
      source: "worked/prompt-anatomy.py",
    },
    { kind: "text", text: "Next, Module 06's four classification prompts, each split into its parts. Only the message changes from query to query; everything else is paid again on every request:" },
    {
      kind: "table",
      caption: "Module 06's four prompts, part by part (tokens; message and total are means over 400 test queries)",
      columns: ["model", "prompt", "instruction", "categories", "format", "examples", "message", "output indicator", "template", "total", "Ollama's count matches"],
      rows: [
        ["gemma4:12b", "names", 18, 47, 8, "—", 16.41, 3, 13, 105.41, "400 of 400"],
        ["gemma4:12b", "descriptions", 18, 163, 8, "—", 16.41, 3, 13, 221.41, "400 of 400"],
        ["gemma4:12b", "letters", 18, 173, 10, "—", 16.41, 3, 13, 233.41, "400 of 400"],
        ["gemma4:12b", "fewshot", 18, 173, 10, 467, 16.41, 3, 13, 700.4, "400 of 400"],
        ["qwen2.5-coder:1.5b", "names", 17, 38, 8, "—", 15.09, 2.14, 29, 109.23, "400 of 400"],
        ["qwen2.5-coder:1.5b", "descriptions", 17, 142, 7, "—", 15.09, 2.14, 29, 212.23, "400 of 400"],
        ["qwen2.5-coder:1.5b", "letters", 17, 152, 8, "—", 15.09, 2.14, 29, 223.23, "400 of 400"],
        ["qwen2.5-coder:1.5b", "fewshot", 17, 152, 8, 438, 16.09, 2.14, 29, 662.23, "400 of 400"],
      ],
      source: "worked/prompt-anatomy.py",
    },
    { kind: "text", text: "Finally, what each prompt cost when Module 06 ran it through Ollama, and what it bought:" },
    {
      kind: "table",
      caption: "What each prompt cost on Ollama (400 test queries)",
      columns: ["model", "prompt", "prompt tokens", "output tokens", "outside the message", "median ms", "accuracy"],
      rows: [
        ["gemma4:12b", "names", 105.4, 3.72, "85.0%", 89, "75.0%"],
        ["gemma4:12b", "descriptions", 221.4, 3.59, "92.7%", 127, "88.3%"],
        ["gemma4:12b", "letters", 233.4, 2, "93.1%", 128.5, "88.5%"],
        ["gemma4:12b", "fewshot", 700.4, 2, "97.7%", 239, "88.8%"],
        ["qwen2.5-coder:1.5b", "names", 109.2, 3.01, "86.6%", 27, "55.8%"],
        ["qwen2.5-coder:1.5b", "descriptions", 212.2, 3.06, "93.0%", 27, "71.8%"],
        ["qwen2.5-coder:1.5b", "letters", 223.2, 2.01, "93.4%", 23, "53.5%"],
        ["qwen2.5-coder:1.5b", "fewshot", 662.2, 2, "97.6%", 24, "57.5%"],
      ],
      source: "worked/prompt-anatomy.py",
    },
  ],
  concept: [
    {
      heading: "Messages become one string",
      paragraphs: [
        "A chat template is a small program, written in Jinja and shipped with the tokenizer, that turns a list of messages into text. Qwen2.5 uses ChatML: each message becomes `<|im_start|>`, the role, a newline, the content, `<|im_end|>` and a newline. Gemma 4 starts with `<bos>` and wraps each message in `<|turn>` and `<turn|>`, and it calls the assistant \"model\". Each marker is a single token in the model's vocabulary (262,144 tokens for Gemma 4, 151,665 for Qwen2.5), and the model learned during instruction tuning that they separate turns.",
        "The template ends with the **generation prompt**: the opening of the assistant's turn, left unfinished. The model's next tokens are then its reply, not more of your message. Hugging Face exposes this as `apply_chat_template(messages, add_generation_prompt=True)`; Ollama applies the model's template whenever you call `/api/chat` or `/api/generate` without `raw`. Without the generation prompt, the same system and user message are 7 tokens shorter for gemma and 3 for qwen.",
        "Some templates add text as well as markers. Qwen's adds a default system prompt whenever the conversation doesn't start with a system message, 16 tokens you never wrote. Send an empty system message and the block stays empty instead.",
      ],
      formula: {
        expr: "prompt tokens = template tokens + Σ tokens of each message",
        symbols: [{ sym: "template tokens", meaning: "special tokens, role names, newlines and any default text the template adds" }],
        example: "gemma4:12b, system \"You route bank messages.\" (5 tokens) and user \"My card has not arrived.\" (6): 18 + 5 + 6 = 29.",
      },
      mistake: "Assuming the conversation you send is what the model reads. Render it and look: `apply_chat_template(messages, tokenize=False)` in Python, or `ollama show --template <model>` for the template Ollama uses. Every number in this module depends on the rendered string, not on the message list.",
      lab: { view: "anatomy-template", label: "What the model reads", task: "Pick qwen2.5-coder:1.5b and switch between \"a system and a user message\" and \"a user message only\". Which is longer, and which tokens did you not write?" },
    },
    {
      heading: "Small details change the string",
      paragraphs: [
        "Gemma 4 can think before it answers. With thinking off, its generation prompt also writes an empty thought channel, `<|channel>thought\\n<channel|>`, so the model's first token starts the answer. With thinking on, the template puts `<|think|>` at the start of the system turn instead, opening a system turn if you gave none, and leaves the model's turn open. That's why the thinking prompt is 2 tokens shorter than the plain one. Module 06 asked Ollama for `think: false`, and its counts include those four extra tokens.",
        "The two templates treat whitespace differently. Gemma's removes spaces and newlines around each message, so a padded message costs the same 19 tokens as a clean one; Qwen's keeps them, and the same message costs one token more. Gemma's also removes earlier thinking from the model's past turns, so a conversation history doesn't pay for old reasoning.",
        "Your exercise templates reproduce the official renderings exactly; we checked them on 3,000 random conversations of system, user and assistant messages, with and without thinking. Tools, images and thinking inside past turns are left out.",
      ],
      mistake: "Testing a prompt through one route and deploying it through another. Ollama, the Hugging Face template and a hosted API can each wrap the same messages differently. Ours agreed on every one of the 3,200 prompts, but check yours the same way: compare the token counts, or render the prompt both ways.",
      lab: { view: "anatomy-template", label: "What the model reads", task: "Pick gemma4:12b and compare \"system and user\" with \"thinking switched on\". Which tokens appear, which disappear? Then write your own padded message for both models." },
    },
    {
      heading: "The parts of a prompt",
      paragraphs: [
        "Module 06's prompts share one structure. An **instruction** says what to do (\"You route messages from a bank's customers. Choose exactly one category for the message.\"). **Context** gives what's needed to do it: here, the list of categories, as bare names or with a description each. A **format instruction** says how to answer (\"Answer with the category name only.\"). The few-shot prompt adds **examples**, two solved messages per category. Then come the **data**, the customer's message, and an **output indicator**, \"Category:\" or \"Letter:\", which is the line the model completes.",
        "The parts cost very different amounts. Descriptions turn a 47-token list into 163 tokens for gemma; twenty examples add 467 more, over four times the whole names prompt. The message, the only part that differs between requests, is 15 to 16 tokens on average.",
        "Tokens don't respect your part boundaries. Qwen's tokenizer merges a message's final question mark or full stop with the newline that follows, so its output indicator is 1 token for some queries and 2 for others. We count a token in the part holding its first character, using the tokenizer's character offsets.",
      ],
      formula: {
        expr: "tokens(part) = |{t : start(t) ∈ part}|",
        symbols: [{ sym: "start(t)", meaning: "the character offset where token t begins in the templated text" }],
        example: "In \"…sent.\\nCategory:\" Qwen reads \".\\n\" as one token: it starts in the message, so the output indicator keeps only \"Category\" and \":\".",
      },
      lab: { view: "anatomy-parts", label: "The parts of a prompt", task: "Switch the prompt from names to fewshot with the gemma4:12b tokenizer. Which part grows, and what share of the prompt is the message by the end?" },
    },
    {
      heading: "What the parts cost, and what they buy",
      paragraphs: [
        "On a hosted API you pay per token, and every part except the message is paid again on every request: 85% to 98% of these prompts. Time grows with the prompt too. gemma4:12b's median request took 89 ms with the names prompt and 239 ms with the few-shot one, although the few-shot answers are shorter (2 tokens against 3.7): the extra time went on the longer prompt. qwen2.5-coder:1.5b stayed between 23 and 27 ms whatever the prompt.",
        "Some parts pay for themselves. Category descriptions cost 116 more tokens for gemma (103 for qwen) and lift gemma from 75.0% to 88.3% and qwen from 55.8% to 71.8%. Twenty examples cost 467 more and move gemma from 88.5% to 88.8%: one query out of 400, well within chance (lesson 9 shows how to test that). Asking for a letter instead of a name nearly halves gemma's output tokens and leaves its accuracy where it was, but drops qwen from 71.8% to 53.5%. Lessons 2 to 4 measure such changes one part at a time.",
        "Order matters for cost as well. Providers that cache prompts, OpenAI for one, reuse their work only for an unchanged prefix: the tokens before the first one that changed. Module 06's prompts put every fixed part first and the message last, so all requests share everything before the message.",
      ],
      mistake: "Putting per-request data (the message, a date, a customer id) near the top of a prompt. Every token after the first change has to be processed again, so a cached prefix can't help; keep the fixed parts first.",
      lab: { view: "anatomy-cost", label: "What each part costs", task: "Find the prompt that costs most per point of accuracy for each model. Then set 100,000 requests and compare the names and few-shot prompts' token bills." },
    },
  ],
  guided: "Before opening **What the model reads**, predict which model turns a lone user message into the longer prompt. Then, before **What each part costs**, guess what share of the few-shot prompt is the same in every request.",
  build: {
    id: "m08-prompt-anatomy",
    title: "Write two chat templates and count a prompt's parts",
    packages: [],
    data: "m08",
    parts: [
      part("prompt-anatomy", "p1", "Write Qwen2.5's ChatML template, default system prompt included, and match the official renderings.", ["Prepend `{\"role\": \"system\", \"content\": DEFAULT_SYSTEM}` when `messages[0][\"role\"] != \"system\"`.", "`\"\".join(f\"<|im_start|>{m['role']}\\n{m['content']}<|im_end|>\\n\" for m in messages)`, then `<|im_start|>assistant\\n` if asked."]),
      part("prompt-anatomy", "p2", "Write Gemma 4's template, with the thinking switch, and match the official renderings.", ["Pop a leading system message; open a system turn if there is one or thinking is on, with `<|think|>\\n` first when thinking.", "Strip every content, call the assistant `model`, and end with `<|turn>model\\n` plus the empty thought channel when thinking is off."]),
      part("prompt-anatomy", "p3", "Split Module 06's prompts into their parts and count each part's tokens from the tokenizer's character offsets.", ["`content.find` returns −1 when a part is missing; `rindex` finds the last \"\\n\\nMessage: \", after the examples.", "For each token, `i = start - content_start`, then the first span with `a <= i < b`, or \"template\"."]),
    ],
  },
  local: [localListing("chat-templates", "Render a conversation with each model's own template", ["transformers", "jinja2"])],
  checks: [
    { id: "m08-pa-default", prompt: "Module 06 sent qwen2.5-coder:1.5b each classification prompt as one user message. What else did the model read?", options: ["Nothing: Ollama sends the text as it is", "ChatML markers around the message, a generation prompt, and Qwen's default system prompt, which the template adds when no system message is given", "Only the generation prompt", "A copy of Module 06's descriptions"], correctIndex: 1, explanation: "Qwen's template adds \"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\" when the conversation has no system message: 29 template tokens per prompt. Ollama's counts confirm it on all 1,600 of qwen's prompts." },
    { id: "m08-pa-generation", prompt: "Why does a chat template end with the opening of the assistant's turn?", options: ["To save tokens", "So the model's next tokens are its reply rather than more of the user's message", "Because the model can't read the last message otherwise", "It marks where the system prompt goes"], correctIndex: 1, explanation: "That's the generation prompt (`add_generation_prompt=True`). Gemma 4 also adds an empty thought channel there when thinking is off, so its first token starts the answer." },
    { id: "m08-pa-cost", prompt: "A team adds today's date to the top of a long, fixed prompt. What happens to prompt caching on a provider that caches prefixes?", options: ["Nothing: caching compares whole prompts by meaning", "The prefix now changes every day, so the cached work stops after the date's first token and the fixed part is processed again", "The cache grows larger", "Only the date is processed again"], correctIndex: 1, explanation: "Caches reuse work only up to the first token that differs. Keep fixed parts first and per-request data last, as Module 06's prompts do." },
  ],
  oneSentence: "A model reads one string, not your messages: its chat template wraps them in special tokens and sometimes text you never wrote, so look at the rendered prompt, count what each part costs, and keep the fixed parts first.",
  deeper: [
    { label: "Hugging Face, Chat templates", url: "https://huggingface.co/docs/transformers/main/en/chat_templating", adds: "apply_chat_template, the generation prompt, and how templates are stored with the tokenizer." },
    { label: "Gemma prompt formatting and control tokens", url: "https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4", adds: "Gemma 4's turn, thinking and tool-calling tokens, from the model's authors." },
    { label: "OpenAI, Prompt caching", url: "https://platform.openai.com/docs/guides/prompt-caching", adds: "How a provider reuses an unchanged prompt prefix, and its minimum lengths." },
  ],
};
