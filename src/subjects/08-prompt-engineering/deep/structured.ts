import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const structured: DeepLesson = {
  why: [
    "When a program reads the model's answer, almost-right JSON is as useless as none. A code fence around it, a number written as a string or a category that isn't on the list breaks whatever step comes next. There are two ways to get JSON. You can ask for it in words and read the answer defensively. Or you can pass a JSON schema as Ollama's `format`, and while the answer is being generated, every token that can't lead to a valid answer is ruled out.",
    "This lesson uses the extraction recordings from this module's first version. Each of 8 bank tickets asks for four fields: category, amount, currency, and whether it's urgent. Both models answered under 16 prompt variants, 4 samples each. For the first sample Ollama also returned each token's probability as the model computed it, before any schema had its say, along with the model's five most likely tokens. So we can see every place where the schema overrode the model, and what the model wanted instead. You'll write the reader, the schema check and the mask yourself.",
    "No model was run for this lesson. Eight tickets are enough to show how each failure happens. They're not enough to measure how often a technique helps, so for that we cite published studies.",
  ],
  worked: [
    { kind: "text", text: "Each prompt group below is 4 of the 16 prompt variants (with or without a system role and two examples), 8 tickets, 4 samples: 128 answers per model. \"Reasoning first\" asks for step-by-step reasoning before the JSON; with the schema, the reasoning goes into a `reasoning` field that comes first. Three ways of reading an answer, each one more lenient than the last:" },
    {
      kind: "table",
      caption: "Reading 128 answers per prompt group, without and with the schema (16 prompts × 8 tickets × 4 samples per model)",
      columns: ["model", "prompt", "answers", "JSON as written", "after removing a ``` fence", "last {…} block", "fits the schema"],
      rows: [
        ["gemma4:12b", "direct", 128, 30, 128, 128, 128],
        ["gemma4:12b", "reasoning first", 128, 0, 0, 128, 128],
        ["gemma4:12b", "direct, schema", 128, 128, 128, 128, 128],
        ["gemma4:12b", "reasoning first, schema", 128, 128, 128, 128, 128],
        ["qwen2.5-coder:1.5b", "direct", 128, 31, 123, 128, 120],
        ["qwen2.5-coder:1.5b", "reasoning first", 128, 0, 0, 127, 112],
        ["qwen2.5-coder:1.5b", "direct, schema", 128, 128, 128, 128, 128],
        ["qwen2.5-coder:1.5b", "reasoning first, schema", 128, 128, 128, 128, 128],
      ],
      source: "worked/structured.py",
    },
    {
      kind: "table",
      caption: "What broke the schema in qwen2.5-coder:1.5b's answers without it (128 answers per group)",
      columns: ["problem", "direct", "reasoning first"],
      rows: [
        ["amount is not a number", 1, 12],
        ["category not in the list", 7, 3],
        ["no JSON object", 0, 1],
      ],
      source: "worked/structured.py",
    },
    { kind: "text", text: "With the schema, the recorded probabilities show where it overrode the model. These are the temperature-0 runs without a system role (with one, the overrides repeat):" },
    {
      kind: "table",
      caption: "The first token: the model's own top choice and what the schema let through (temperature 0, no system message)",
      columns: ["model", "prompt", "runs", "overridden", "model's top first token", "model's probability for it", "token written", "written token's probability"],
      rows: [
        ["gemma4:12b", "direct", 8, 8, "'```'", "1.000", "'{'", "<0.001"],
        ["gemma4:12b", "direct, 2 examples", 8, 8, "'```'", "0.572–0.808", "'{\"'", "0.192–0.428"],
        ["gemma4:12b", "reasoning first", 1, 1, "'```'", "1.000", "'{'", "<0.001"],
        ["qwen2.5-coder:1.5b", "direct", 8, 8, "'```'", "0.835–0.863", "'{\\n'", "0.096–0.115"],
        ["qwen2.5-coder:1.5b", "direct, 2 examples", 8, 8, "'```'", "0.548–0.687", "'{\"'", "0.130–0.200"],
        ["qwen2.5-coder:1.5b", "reasoning first", 2, 2, "'To'", "0.679–0.699", "'{\\n'", "0.005–0.007"],
      ],
      source: "worked/structured.py",
    },
    {
      kind: "table",
      caption: "Overrides after the first token, with the model's own probabilities",
      columns: ["model", "prompt", "ticket", "token", "text so far", "model's top choice", "written instead"],
      rows: [
        ["qwen2.5-coder:1.5b", "direct, 2 examples", "x7", 4, "'{\"category\":\"'", "'payment' 0.300", "'loan' 0.297"],
        ["qwen2.5-coder:1.5b", "reasoning first", "x3", 4, "'{\\n  \"'", "'category' 0.989", "'reason' 0.004"],
        ["qwen2.5-coder:1.5b", "reasoning first", "x3", 63, "'rue. The category is \"'", "'fra' 0.462", "',' <0.001"],
        ["qwen2.5-coder:1.5b", "reasoning first", "x3", 65, "'. The category is \", \"'", "' and' 0.214", "'category' 0.001"],
        ["qwen2.5-coder:1.5b", "reasoning first", "x3", 79, "'null, \"currency\": null'", "'\\n' 0.601", "',' 0.308"],
        ["qwen2.5-coder:1.5b", "reasoning first", "x5", 4, "'{\\n  \"'", "'category' 0.983", "'reason' 0.007"],
        ["qwen2.5-coder:1.5b", "reasoning first", "x5", 63, "'alues.\",\\n  \"category\":'", "' null' 0.764", "' \"' 0.233"],
      ],
      source: "worked/structured.py",
    },
    { kind: "text", text: "And whether the fields were right. An answer that breaks the schema scores no fields:" },
    {
      kind: "table",
      caption: "Valid is not right: fields matching the ticket's answer (8 tickets × 4 fields per prompt)",
      columns: ["model", "prompt", "fields right at temperature 0 (of 128)", "fields right, all 4 samples (of 512)", "output tokens per answer"],
      rows: [
        ["gemma4:12b", "direct", 128, 512, 31],
        ["gemma4:12b", "reasoning first", 128, 512, 125],
        ["gemma4:12b", "direct, schema", 128, 512, 28],
        ["gemma4:12b", "reasoning first, schema", 128, 512, 107],
        ["qwen2.5-coder:1.5b", "direct", 113, 417, 33],
        ["qwen2.5-coder:1.5b", "reasoning first", 96, 367, 195],
        ["qwen2.5-coder:1.5b", "direct, schema", 115, 445, 26],
        ["qwen2.5-coder:1.5b", "reasoning first, schema", 105, 402, 99],
      ],
      source: "worked/structured.py",
    },
  ],
  concept: [
    {
      heading: "Asking for JSON in words",
      paragraphs: [
        "The prompt ends \"Reply in JSON with the keys category, amount, currency, urgent.\" Both models did, in their own way. gemma4:12b wrapped its direct answers in a ```json fence: all 64 without examples, and 34 of 64 even when the two examples showed bare JSON. A plain `json.loads` read 30 of its 128 direct answers. After removing the fence it read all 128. Reasoning-first answers put prose before the JSON, and only a reader that takes the last balanced {…} block finds it. With that reader, every gemma answer fit the schema.",
        "qwen2.5-coder:1.5b also produced JSON nearly every time, but 24 of its 256 answers without the schema didn't fit. Amounts came as strings (\"2500\", \"50.00\"). Categories came that aren't on the list (payment, invoice, transaction, email). One answer had a `// Assuming INR` comment inside the JSON, which JSON doesn't allow. A lenient reader recovers JSON from formatting. It can't fix a field, and it shouldn't guess: \"2500\" may be safe to convert, but \"payment\" has no right category to turn into.",
        "So reading an answer takes two steps: find the JSON, then check it against the schema. Report both counts, because they fail for different reasons and need different fixes.",
      ],
      mistake: "Checking types with Python's isinstance. isinstance(True, int) is True, so a check for a number lets true through as an amount. JSON has separate number and boolean types: compare the exact type, or use a JSON-schema validator.",
      lab: { view: "structured-read", label: "What came back", task: "Pick qwen2.5-coder:1.5b, reasoning first, and turn on \"Only answers that break the schema\". Which problem is most common, and would a stricter instruction or a schema prevent it?" },
    },
    {
      heading: "The mask",
      paragraphs: [
        "With a schema, the model itself doesn't change. At each step it computes the probability of every token in its vocabulary, as in Module 04. The runtime then rules out every token after which the text could no longer become an answer that fits the schema, and chooses among the rest. At temperature 0 that's the most likely allowed token. Willard and Louf (2023) showed how to make this cheap: turn the schema into a regular expression, compile that into a state machine, and work out in advance which tokens are allowed in each state.",
        "The recordings show the mask at work from the first token. gemma4:12b gave ``` a probability of 1.000 and { less than 0.001; the schema allowed only the second, and { was written. Every one of the 35 recorded runs began with such an override, and in each the written token was the model's most likely allowed choice among its top five, or outside them when all five were ruled out. The probabilities in the recordings are the model's own, before the mask: that's why a written token can show a probability below 0.001.",
        "Your exercise does the same test: can this text still grow into a valid answer? It agrees with Ollama on every token in the recordings except one. After `\"currency\": null`, Ollama refused a newline that JSON allows. Runtimes differ in details like where they allow whitespace, so test the one you use.",
      ],
      formula: {
        expr: "p′(t) = p(t) · allowed(t) / Σᵤ p(u) · allowed(u)",
        symbols: [
          { sym: "p(t)", meaning: "the model's probability for token t" },
          { sym: "allowed(t)", meaning: "1 if the text so far plus t can still become a valid answer, else 0" },
        ],
        example: "qwen, ticket x7, after {\"category\":\": payment 0.300 is ruled out; loan 0.297 / (0.297 + 0.191 + 0.069) = 0.533 of the allowed top 5.",
      },
      mistake: "Thinking the schema teaches the model the format. It only removes choices. When the token the model is made to write had a tiny probability, as gemma's { at under 0.001, the model is being pushed off the path it wanted, and everything after that token is generated from a context it didn't choose.",
      lab: { view: "structured-mask", label: "The mask, token by token", task: "Open qwen2.5-coder:1.5b, direct with 2 examples, ticket x7, and step to token 4. Which allowed category does the mask pick, and how close was the race? Then open gemma's direct x1: what did gemma want at token 1?" },
    },
    {
      heading: "Valid is not right",
      paragraphs: [
        "With the schema, every answer from both models fit it. Correctness barely moved. qwen's fields right went from 113 to 115 of 128 at temperature 0, and from 417 to 445 of 512 over all four samples. Much of that gain is answers that had scored nothing for breaking the schema and now count. gemma was right on every field with or without the schema.",
        "Ticket x7 shows how fragile a rescue can be. With the examples and the schema, qwen's top choice for the category was payment (0.300), which isn't on the list; the mask chose loan (0.297), the right answer. Without the schema, the same prompt answered loan straight away. The forced first token, {\" instead of ```, changed the context for everything after it. On ticket x3, the schema run invented a currency (USD) that the unconstrained run left null. The schema allows any string there, so the made-up value passes.",
      ],
      mistake: "Treating a schema-valid answer as a correct one. The schema fixes the shape: keys, types, allowed values. It can't know that \"USD\" isn't in the message. Check values against the source where you can (does the currency or amount appear in the text?), and measure field accuracy separately from validity.",
      lab: { view: "structured-read", label: "What came back", task: "Pick qwen2.5-coder:1.5b, direct, schema, and find ticket x3's answers. Compare their currency with the ticket's text." },
    },
    {
      heading: "Field order and room to think",
      paragraphs: [
        "A model writes left to right, so the order of fields is the order of thought. Ollama generated the keys in the schema's order, in all 512 schema answers. When the reasoning-first schema listed reasoning before the answer fields, qwen wanted to start with category (0.989), and the mask made it write reasoning first. That's the point: reasoning written after the answer can only justify it. If you want a model to reason before answering in JSON, put the reasoning field first.",
        "A string field gives the model room, but on the schema's terms. On ticket x3, qwen wrote `The category is \"` inside its reasoning, meaning to quote the category. In JSON that quote mark ends the string. The mask then ruled out \"fra…\" (fraud, 0.462) and forced a comma and the next key, and qwen answered account; the ticket's answer is card. Without the schema, the same prompt reasoned freely and answered card. The schema also shortened qwen's reasoning, from 195 to 99 output tokens per answer.",
        "Tam et al. (2024) report that format restrictions significantly reduce reasoning performance, and the stricter the format, the larger the drop. Eight tickets can't confirm that; gemma was right on every field either way. The Ollama documentation suggests also putting the schema in the prompt, which ours didn't. For hard reasoning, consider letting the model reason freely and then extracting the JSON in a second step (lesson 8).",
      ],
      mistake: "Putting the answer fields before the reasoning field, or leaving the order to chance. The answer is then fixed before any reasoning is written. List reasoning first, and check the order the runtime actually generates.",
      lab: { view: "structured-mask", label: "The mask, token by token", task: "Open qwen2.5-coder:1.5b, reasoning first, ticket x3, and press Next override until you reach token 63. Read the reasoning so far: what was the model about to write?" },
    },
  ],
  guided: "Before opening **What came back**, guess how many of gemma4:12b's 128 direct answers a plain `json.loads` can read. Before **The mask, token by token**, guess what probability gemma gave the first token the schema made it write.",
  build: {
    id: "m08-structured",
    title: "Read the answer, check it against the schema, and replay the schema's mask",
    packages: [],
    data: "m08",
    parts: [
      part("structured", "p1", "Find the JSON in an answer: as written, after removing a ``` fence, or the last balanced {…} block, and say which.", ["`re.sub(r\"^```(?:json)?\\s*\", \"\", text.strip(), flags=re.I)` removes an opening fence; do the same for the closing one.", "Walk back from `output.rfind(\"}\")`, adding 1 for } and subtracting 1 for {, until the count is back to 0 at a {."]),
      part("structured", "p2", "Check a value against a JSON schema (type, enum, required, properties) and list every problem with its path.", ["`type(x) in (int, float)` is a number; `isinstance` would accept True.", "Stop at a wrong type or a value outside enum; for an object, recurse into each property that is present, with `path + \".\" + key`."]),
      part("structured", "p3", "Decide whether a text can still grow into an answer that fits the schema, as the runtime does before each token.", ["Build the parts list: `[[word(\"{\")]]`, then per property `[word(\",\" if i else \"\")], [word(json.dumps(k))], [word(\":\")], alternatives(sub)`, then `[[word(\"}\")]]`.", "In each part: if a partial pattern `re.fullmatch`es everything left, return True; otherwise `re.match` a whole pattern and cut it off."]),
      part("structured", "p4", "Mask the model's top tokens, renormalise the allowed ones, and find every recorded override.", ["`allowed = [(t, math.exp(lp)) for t, lp in top if can_continue(prefix + t, schema)]`, then divide by the sum.", "An override is a step where the written token differs from `top[0][0]` and `can_continue(text + top[0][0], schema)` is False."]),
    ],
  },
  local: [],
  checks: [
    { id: "m08-st-mask", prompt: "With the schema, gemma4:12b's first token was { although its own probability for ``` was 1.000. What happened?", options: ["The schema changed gemma's weights for this request", "The runtime ruled out every token that couldn't start a valid answer and took the most likely token left", "Ollama added { to the prompt", "Temperature 0 picked a random token"], correctIndex: 1, explanation: "The model computes its probabilities as always; the mask sets the ruled-out tokens to zero and the choice is made among the rest. That's why the recorded probability of the written token can be below 0.001." },
    { id: "m08-st-valid", prompt: "With the schema, all 256 of qwen2.5-coder:1.5b's answers fit the schema. What does that guarantee?", options: ["That every field is right", "The shape: the keys, the types and the allowed values, but not that the values are true; one schema answer invented a currency the ticket never mentions", "Nothing, schemas are only hints", "That the model reasoned correctly"], correctIndex: 1, explanation: "qwen's fields right went only from 113 to 115 of 128 at temperature 0. A schema stops parse errors and values outside the list, not wrong or made-up values." },
    { id: "m08-st-order", prompt: "You add a reasoning field to the schema so the model can think before it answers. Where should it go?", options: ["After the answer fields, so the answer comes first", "Before the answer fields: the model writes in the schema's order, and reasoning written after the answer can only justify it", "Anywhere, the order doesn't matter", "In a separate request only"], correctIndex: 1, explanation: "Ollama generated the keys in the schema's order; qwen wanted category first but had to write reasoning first. Also watch for quotation marks inside the reasoning: in JSON they end the string." },
  ],
  oneSentence: "Read answers defensively and check them against a schema, or let a schema mask rule out invalid tokens during generation, but remember that the mask only fixes the shape: it overrides the model's own choices, can cut its reasoning short, and never makes a value true.",
  deeper: [
    { label: "Willard and Louf 2023, Efficient guided generation for large language models", url: "https://arxiv.org/abs/2307.09702", adds: "How a schema or regular expression becomes a state machine over the vocabulary, so the mask costs little at each step (the Outlines library)." },
    { label: "Tam et al. 2024, Let me speak freely?", url: "https://arxiv.org/abs/2408.02442", adds: "Format restrictions such as JSON mode lower reasoning performance, and stricter formats lower it more." },
    { label: "Ollama documentation, Structured outputs", url: "https://docs.ollama.com/capabilities/structured-outputs", adds: "The format parameter (\"json\" or a JSON schema), with the advice to also put the schema in the prompt and use temperature 0." },
  ],
};
