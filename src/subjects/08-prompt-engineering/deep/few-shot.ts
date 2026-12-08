import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const fewShot: DeepLesson = {
  why: [
    "A few-shot prompt shows the model solved examples before the real question. No weights change: the model reads the examples like any other part of the prompt. Module 06 compared a prompt with 20 examples against the same prompt without them and reported the totals. Here we go through the same recorded answers query by query, and the totals turn out to hide most of what happened.",
    "Then we ask which examples to show. Module 06 used a fixed set, the first two training queries of each category, for every query. With the MiniLM vectors from Module 06 we can work out what each test query would get if its examples were chosen at random, or by similarity, or one nearest per category, and what those examples already say about the answer. You'll build the selection yourself.",
    "No model was run for this lesson. The model answers are Module 06's recordings, made at temperature 0 on Ollama 0.40.19. How well a model does with examples chosen by similarity we didn't record, so for that we cite published studies and say so.",
  ],
  worked: [
    { kind: "text", text: "Module 06's letters prompt lists the ten categories as A to J and asks for the letter. Its few-shot prompt is the same plus 20 examples, two per category in category order. Both prompts got the same 400 test queries:" },
    {
      kind: "table",
      caption: "Twenty examples or none: Module 06's letters and few-shot prompts, query by query (400 test queries)",
      columns: ["model", "letters: right", "few-shot: right", "answers changed", "became right", "became wrong", "tokens the examples add"],
      rows: [
        ["gemma4:12b", 354, 355, 36, 16, 15, 467],
        ["qwen2.5-coder:1.5b", 214, 230, 185, 61, 45, 438],
      ],
      source: "worked/few-shot.py",
    },
    { kind: "text", text: "Where the answers went. Each letter is the right answer for exactly 40 queries:" },
    {
      kind: "table",
      caption: "How often each letter was answered (each is right 40 times)",
      columns: ["letter", "category", "gemma4:12b, letters", "gemma4:12b, few-shot", "qwen2.5-coder:1.5b, letters", "qwen2.5-coder:1.5b, few-shot"],
      rows: [
        ["A", "arrival", 33, 47, 8, 9],
        ["B", "delivery_time", 45, 32, 89, 39],
        ["C", "lost_card", 44, 41, 36, 32],
        ["D", "compromised", 48, 42, 35, 39],
        ["E", "unknown_payment", 29, 36, 98, 66],
        ["F", "declined", 42, 41, 3, 27],
        ["G", "not_working", 42, 43, 42, 36],
        ["H", "pending_payment", 40, 43, 4, 2],
        ["I", "not_received", 29, 30, 60, 0],
        ["J", "pending_transfer", 48, 45, 25, 150],
      ],
      source: "worked/few-shot.py",
    },
    { kind: "text", text: "Next, which examples each test query would get from the 400 training queries (40 per category) under different rules, measured with the cosine similarity of their MiniLM vectors. \"Majority category is right\" counts queries where the category most of the examples share, with ties going to the most similar, is the query's own. Random rows are exact expected values:" },
    {
      kind: "table",
      caption: "Examples for each test query, chosen from the 400 training queries (MiniLM similarity, 400 test queries)",
      columns: ["examples chosen", "examples per query", "queries whose category is among them", "examples in the query's category", "categories per query (mean)", "majority category is right"],
      rows: [
        ["Module 06's fixed set, 2 per category", 20, 400, "10.0%", 10, 269],
        ["random (expected)", 4, 138, "10.0%", 3.45, "—"],
        ["random (expected)", 20, 354, "10.0%", 8.85, "—"],
        ["nearest", 1, 359, "89.8%", 1, 359],
        ["nearest", 4, 389, "83.8%", 1.39, 358],
        ["nearest", 8, 397, "78.7%", 1.78, 358],
        ["nearest", 20, 398, "67.5%", 2.85, 344],
        ["nearest of each category", 10, 400, "10.0%", 10, 359],
      ],
      source: "worked/few-shot.py",
    },
  ],
  concept: [
    {
      heading: "Twenty examples, query by query",
      paragraphs: [
        "For gemma4:12b the examples added one right answer, 354 to 355, while tripling the prompt. The totals suggest nothing happened, but 36 answers changed: 16 became right and 15 became wrong. For qwen2.5-coder:1.5b they added 16, 214 to 230, by changing 185 of 400 answers, 61 to right and 45 to wrong. A small net gain can sit on top of a lot of movement, and the queries that got worse are failures that weren't there before.",
        "The letter counts show where the movement went. Without examples qwen answered I (not_received) 60 times. With them it never answered I, and answered J (pending_transfer) 150 times instead of 25. Only the examples changed between the two prompts, so the examples caused it. J's examples come last, just before the query, and Zhao et al. (2021) describe exactly this pull toward labels near the end of a few-shot prompt (recency bias). From one order we can't tell whether position is the cause. J is also last in the category list of both prompts, and that alone gave 25.",
      ],
      formula: {
        expr: "net gain = became right − became wrong; answers changed ≥ became right + became wrong",
        symbols: [{ sym: "answers changed", meaning: "queries where the two prompts' answers differ, right or wrong" }],
        example: "qwen2.5-coder:1.5b: 61 − 45 = +16 right answers, out of 185 changed answers.",
      },
      mistake: "Comparing two prompts by their totals alone. +1 can mean nothing changed or that 36 answers moved. Count changed, gained and lost answers, and look at the distribution of answers: a model that has stopped producing one category entirely shows up there and nowhere else.",
      lab: { view: "fewshot-effect", label: "Twenty examples or none", task: "Pick qwen2.5-coder:1.5b and compare the letter bars of the two prompts. Then step through queries whose right answer is I: what does the few-shot prompt answer instead?" },
    },
    {
      heading: "Which examples: fixed, random or nearest",
      paragraphs: [
        "Module 06 gave every query the same 20 examples, two per category. That covers every category, but the examples aren't chosen for the query: the most similar of the 20 has the query's category for only 269 of 400 test queries. Four random training queries would include the query's category 34.5% of the time on average.",
        "Choosing by similarity changes that completely. Embed the query, take the k training queries whose vectors are closest by cosine similarity, and use those. With k = 4 the query's category is among its examples for 389 of 400 queries, and 83.8% of all the examples share it. Liu et al. (2021) found that retrieving similar examples consistently beat random ones for GPT-3, by large margins on some tasks. We haven't measured it on our models.",
        "This table also contains a baseline. The single nearest training query has the right category for 359 of 400 test queries, 89.75%, with no language model at all. That's more than gemma4:12b scored with the fixed examples (355) and more than Module 06's trained MiniLM classifier (87.75%). If you retrieve examples, the vote of those examples is the number your prompt has to beat to be worth its cost.",
      ],
      formula: {
        expr: "sim(q, x) = (q · x) / (‖q‖ ‖x‖); examples(q) = the k training queries x with the largest sim(q, x)",
        symbols: [{ sym: "q, x", meaning: "the MiniLM vectors of the query and of a training query" }],
        example: "For 389 of the 400 test queries, the 4 nearest training queries include one of the query's own category.",
      },
      mistake: "Retrieving similar examples and crediting the language model with the accuracy. The examples nearly hand over the answer: the nearest one alone is right 89.75% of the time here. Report the retrieval vote next to the prompt's accuracy.",
      lab: { view: "fewshot-select", label: "Choosing the examples", task: "Pick nearest with k = 4 and step through the test queries until the examples disagree with each other. Then switch to the fixed set for the same query: which of the 20 is most similar, and is it the right category?" },
    },
    {
      heading: "Balance and order",
      paragraphs: [
        "Nearest examples are rarely balanced. With k = 8, a query's examples cover 1.78 categories on average, and 78.7% of them share one category. When that category is right this helps; when it's wrong, all the evidence points the same way. Zhao et al. (2021) showed that few-shot predictions also lean toward labels that are frequent in the examples (majority-label bias). With nearest examples, the frequent label is the one the neighbours share, so the two pulls point the same way.",
        "One remedy combines both ideas: the nearest example of each category, ten in all, every category present once. Order them from least to most similar, so the most similar ends up last, next to the query. Its category is right for 359 of 400 queries. Whether that helps a model, and in which order, depends on the model. Lu et al. (2022) showed that the order of the same few-shot examples alone can make the difference between near state-of-the-art and random-guess performance, and that a good order for one model doesn't transfer to another.",
      ],
      mistake: "Grouping examples by category in a fixed order, the same for every query. The last category's examples always come last, and Module 06's prompt did exactly that: J came last, and qwen answered J 150 times. Shuffle the order, or put the most relevant example last, and test more than one order.",
      lab: { view: "fewshot-select", label: "Choosing the examples", task: "Switch to nearest of each category. Read the last three examples for a few queries: is the last one always the query's category?" },
    },
    {
      heading: "What the examples teach",
      paragraphs: [
        "It seems obvious that a model learns the mapping from the examples' labels. Min et al. (EMNLP 2022) tested that on classification and multiple-choice tasks: replacing the labels in the examples with random ones barely hurt, consistently over 12 models including GPT-3. What mattered were the set of possible labels, the kind of input text and the overall format of the sequence. For a prompt that already lists and describes its categories, as Module 06's does, that may be why twenty examples moved gemma by one answer.",
        "So write examples to teach what instructions teach badly. Show the exact answer format you'll parse, inputs that look like real traffic (short, misspelt, angry), and the boundary cases that descriptions can't settle. And keep every example's answer in exactly the format the instructions ask for, because the examples are what the model imitates.",
      ],
      mistake: "Adding examples by habit to a prompt whose instructions already work. Each example is paid on every request, 438 to 467 tokens for twenty here, and it changes answers you were already getting right. Add examples where a measurement shows they help.",
    },
  ],
  guided: "Before opening **Twenty examples or none**, guess how many of gemma4:12b's 400 answers changed when 20 examples were added, given that its accuracy rose by one. Before **Choosing the examples**, guess how often the single nearest training query has the right category.",
  build: {
    id: "m08-few-shot",
    title: "Retrieve examples, measure what they hold, balance and order them",
    packages: ["numpy"],
    data: "m08",
    parts: [
      part("few-shot", "p1", "Find each query's k most similar training queries by cosine similarity of their MiniLM vectors.", ["Divide each row by `np.linalg.norm(rows, axis=1, keepdims=True)`; then `Q @ P.T` is the cosine similarity.", "`np.argsort(-sims, axis=1, kind=\"stable\")[:, :k]` sorts most similar first, ties by index."]),
      part("few-shot", "p2", "Measure what the chosen examples hold: queries whose category is among them, the share in the query's category, categories per query and the majority vote; and the chance a random draw covers a category.", ["`Counter(labels)` counts categories; return the first label whose count is the maximum.", "`1 - math.comb(360, k) / math.comb(400, k)`, written with the arguments."]),
      part("few-shot", "p3", "Choose the nearest example of each category and order them so the most similar comes last.", ["Walk `np.argsort(-sims, kind=\"stable\")` and keep a dict of how many of each category you've taken.", "Return `picked[::-1]`."]),
    ],
  },
  local: [],
  checks: [
    { id: "m08-fs-net", prompt: "Adding 20 examples raised gemma4:12b from 354 to 355 right answers out of 400. What can you conclude?", options: ["The examples changed nothing", "Little about stability: 36 answers changed, 16 became right and 15 became wrong; the net +1 hides that", "The examples made gemma 0.25 points better, a reliable gain", "The examples should be removed because they cost tokens"], correctIndex: 1, explanation: "Totals hide movement. Query by query, 36 answers differ between the prompts. Whether a difference like this is more than noise is lesson 9's question." },
    { id: "m08-fs-baseline", prompt: "You retrieve the 4 training queries most similar to each test query as examples, and the prompt scores 90%. What else should you report?", options: ["Nothing: 90% is the prompt's accuracy", "The examples' own vote: here the nearest training query alone has the right category for 89.75%, with no language model", "The accuracy with random examples only", "The accuracy with 8 examples"], correctIndex: 1, explanation: "Similar examples nearly hand over the answer. The retrieval vote is a cheap baseline that the prompt has to beat to justify its cost." },
    { id: "m08-fs-recency", prompt: "With Module 06's few-shot prompt, qwen2.5-coder:1.5b answered J (the last category, whose examples come last) 150 times out of 400, against 25 without examples. What's a sound next step?", options: ["Remove category J", "Test other example orders (shuffled, or the most relevant last) and compare the answer counts, since recency bias is a known effect and one order can't separate it from other causes", "Add more J examples", "Switch to the letters prompt for good"], correctIndex: 1, explanation: "The examples caused the shift, since they're the only difference between the prompts. Zhao et al. describe a pull toward labels near the end, but from one order we can't tell position from content. Lu et al. show order alone can swing results widely." },
  ],
  oneSentence: "Compare prompts query by query, choose examples per query by similarity but report the examples' own vote as a baseline, balance categories and vary the order, and use examples to teach format and boundaries, not what the instructions already say.",
  deeper: [
    { label: "Liu et al. 2021, What makes good in-context examples for GPT-3?", url: "https://arxiv.org/abs/2101.06804", adds: "Retrieving examples similar to the query beats random examples, and a task-tuned encoder retrieves better still." },
    { label: "Lu et al. 2022, Fantastically ordered prompts (ACL)", url: "https://arxiv.org/abs/2104.08786", adds: "The order of the same examples swings results from near state-of-the-art to random; good orders don't transfer between models." },
    { label: "Min et al. 2022, Rethinking the role of demonstrations (EMNLP)", url: "https://arxiv.org/abs/2202.12837", adds: "Random labels in the examples barely hurt; label space, input distribution and format drive performance." },
  ],
};
