import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const searchTask: DeepLesson = {
  why: [
    "Module 08 asked models to answer from what they already know. A bank's assistant has to answer from the bank's own documents: fee schedules, product terms, policies that change every month and were never in any training set. **Retrieval-augmented generation** (RAG) does this in two moves: search the documents for passages about the question, then put the best few into the prompt. The answer can only be as good as what the search returns. If the right passage isn't in the top few, the best model in the world can't use it.",
    "So this module starts with search, and with measuring it. You can't judge a search system by looking at a few results and feeling good about them. You need a **test collection**: a set of documents, a set of questions, and **judgments** saying which documents answer which question. Then every change, a new tokeniser, an embedding model, a chunk size or a reranker, becomes a number you can compare.",
    "Our collection comes from SQuAD 2.0: 343 Wikipedia paragraphs from 10 articles, and 500 crowd-written questions, each tied to the paragraph it was written from, plus 100 questions with no answer in the text (lesson 9). One caveat comes first, because you'll see it at once. The questions were written while reading the paragraph, so they share its words. A ranker that only counts shared words already puts the right paragraph first for 71% of them.",
  ],
  worked: [
    { kind: "text", text: "Take one question, *What year did King Sigismund III Vasa move his court to Warsaw?*, and rank all 343 paragraphs by how many distinct words they share with it, stop words left out. Here's the top of that ranking:" },
    {
      kind: "table",
      caption: "The word-overlap ranking for one question (top 5 of 343)",
      columns: ["rank", "paragraph", "words shared", "SQuAD's judgment", "graded judgment"],
      rows: [
        [1, "Warsaw ¶3", 8, "not relevant", "holds “1596”"],
        [2, "Warsaw ¶7", 7, "relevant", "gold"],
        [3, "Normans ¶20", 3, "not relevant", "no"],
        [4, "Warsaw ¶13", 3, "not relevant", "no"],
        [5, "Warsaw ¶4", 3, "not relevant", "no"],
      ],
      source: "worked/search-task.py",
    },
    { kind: "text", text: "SQuAD judges only ¶7, the paragraph the question was written from. But ¶3 contains the same sentence: *Warsaw became the capital … when King Sigismund III Vasa moved his court from Kraków to Warsaw in 1596*. The ranker got it right, and the judgment calls it a miss. Now add a second, looser judgment: the gold paragraph gets grade 2, and any other paragraph holding an answer's text gets grade 1. There are two such paragraphs here, ¶3 at rank 1 and one more at rank 83. Every score changes:" },
    {
      kind: "table",
      caption: "One question, scored with two judgments",
      columns: ["metric", "gold paragraph only", "graded (answer-holding paragraphs count 1)"],
      rows: [
        ["hit@1", 0, 1],
        ["recall@10", 1, 0.667],
        ["precision@10", 0.1, 0.2],
        ["reciprocal rank", 0.5, 1],
        ["average precision", 0.5, 0.679],
        ["nDCG@10", 0.631, 0.722],
      ],
      source: "worked/search-task.py",
    },
    { kind: "math", text: "graded AP: relevant at ranks 1, 2 and 83 → (1/1 + 2/2 + 3/83) / 3 = 0.679.   graded nDCG@10 = (1/log₂2 + 2/log₂3) / (2/log₂2 + 1/log₂3 + 1/log₂4) = 2.262 / 3.131 = 0.722" },
    { kind: "text", text: "Now all 500 questions, judged by the gold paragraph. Word-overlap scores are small whole numbers, so ties are common, and the order within a tie is a choice. Here is the same ranker with ties broken three ways, between a random order and an oracle:" },
    {
      kind: "table",
      caption: "Five rankings of the 500 questions, judged by the gold paragraph",
      columns: ["ranking", "hit@1", "recall@10", "MRR", "nDCG@10"],
      rows: [
        ["random order (expected)", 0.003, 0.029, 0.019, 0.013],
        ["word overlap, ties broken against the gold", 0.642, 0.898, 0.736, 0.772],
        ["word overlap, ties by a fixed shuffle", 0.708, 0.942, 0.791, 0.825],
        ["word overlap, ties broken for the gold", 0.864, 0.984, 0.908, 0.926],
        ["oracle (gold always first)", 1, 1, 1, 1],
      ],
      source: "worked/search-task.py",
    },
    { kind: "text", text: "With the shuffle, recall@10 is 0.942, and its 95% interval over 500 questions is 0.918–0.959. The tie rule alone moves it from 0.898 to 0.984, more than the interval's width. The lessons that follow fix the tie rule (the shuffle) before running anything, and report intervals." },
  ],
  concept: [
    {
      heading: "A search test collection: documents, questions, judgments",
      paragraphs: [
        "A search system returns a **ranking**: documents, best first. A person, or a RAG prompt, only reads the top few. So you measure a ranking against **relevance judgments** (often called qrels): for each question, which documents answer it. Documents, questions and judgments together make a test collection. This way of testing goes back to the Cranfield experiments of the 1960s and is how TREC has compared search systems every year since 1992.",
        "Judgments can be **binary** (relevant or not) or **graded** (say 2 = answers it, 1 = partly, 0 = no). They are almost always **incomplete**. Nobody reads 343 paragraphs for each of 500 questions. SQuAD judges one paragraph per question by construction. TREC judges only the pool of documents that the competing systems ranked highest. Anything unjudged is scored as not relevant, which punishes a system for finding a correct document that nobody judged, exactly as Warsaw ¶3 was punished.",
        "For RAG the useful question is whether the retrieved text contains the answer. When lesson 4 cuts paragraphs into smaller chunks, a chunk will count as a hit when it holds a whole answer span *at its position in the gold paragraph*. Matching the answer's text anywhere would be easier, and wrong surprisingly often: for 203 of our 500 questions the answer text also appears in some other paragraph.",
      ],
      mistake: "Judging a hit by whether the answer string appears anywhere in the retrieved text. A year such as 1596 or a name such as Warsaw turns up in many paragraphs that don't answer the question, so string matching counts wrong passages as right.",
      lab: { view: "task-ranking", label: "One question's ranking", task: "Step through the featured questions. For each paragraph marked “holds an answer”, does it really answer the question, or does it only contain the same words?" },
    },
    {
      heading: "Recall@K and precision@K: is it in the top K?",
      paragraphs: [
        "Cut the ranking at K. **Recall@K** is the share of all relevant documents that made the top K. **Precision@K** is the share of the top K that is relevant. In RAG, the top K is what goes into the prompt. Recall@K says whether the answer can reach the model at all. Precision@K says how much of what the model reads is noise.",
        "With exactly one relevant paragraph per question, as here, recall@K is 1 or 0 for each question. It's also called **hit@K** or the hit rate, and hit@1 asks whether the very first result is right. Precision@K can then never exceed 1/K: a perfect system scores precision@10 = 0.1. Both are averaged over the questions.",
        "Pick K to match the system. If your prompt holds five passages, recall@5 is the number that matters. Recall@100 matters for a first stage that a reranker (lesson 7) will reorder.",
      ],
      formula: {
        expr: "recall@K = |relevant ∩ top K| / |relevant|      precision@K = |relevant ∩ top K| / K",
        symbols: [
          { sym: "relevant", meaning: "every document judged relevant for the question, retrieved or not" },
          { sym: "top K", meaning: "the first K documents of the ranking" },
        ],
        example: "Relevant {d7, d4, d8}, ranking d3, d7, d1, d9, d4: recall@5 = 2/3, precision@5 = 2/5.",
      },
      mistake: "Comparing precision@K across test sets with different numbers of relevant documents per question. With one relevant document, precision@10 is at most 0.1, so a low number can be perfect.",
      lab: { view: "task-metrics", label: "Build a ranking", task: "Leave a single grade-2 document at rank 3 and nothing else relevant. Move K from 1 to 10: when does recall jump, and what is the best precision@10 could ever be?" },
    },
    {
      heading: "Reciprocal rank and average precision: how high?",
      paragraphs: [
        "Recall@10 treats rank 1 and rank 10 the same. The **reciprocal rank** is 1 / the rank of the first relevant document: 1 at rank 1, 0.5 at rank 2, 0.1 at rank 10, 0 if nothing relevant was retrieved. Averaged over questions it is the **MRR**, introduced for TREC's question-answering track, where one right answer is all a reader needs.",
        "**Average precision** looks at every relevant document. Walk down the ranking; at each rank r that holds a relevant document, take precision@r. Add these up and divide by the number of relevant documents, including any that were never retrieved: they add 0 and so pull AP down. The mean over questions is **MAP**. With one relevant document per question AP equals the reciprocal rank, so MAP equals MRR. The listing below shows it: 0.780 for both on the full SQuAD dev set.",
        "Any mean hides its spread. MRR 0.791 could come from most questions at rank 1 and a few lost far down. The lab's bars show where the gold paragraph actually lands.",
      ],
      formula: {
        expr: "AP = (1 / |relevant|) · Σ_{r : doc at r is relevant} precision@r      MRR = mean over questions of 1 / rank of first relevant",
        symbols: [
          { sym: "|relevant|", meaning: "all relevant documents for the question, including those never retrieved" },
          { sym: "precision@r", meaning: "relevant documents in the top r, divided by r" },
        ],
        example: "Relevant {d7, d4, d8}, ranking d3, d7, d1, d9, d4: AP = (1/2 + 2/5) / 3 = 0.3; reciprocal rank = 0.5.",
      },
      mistake: "Dividing AP by the relevant documents that were retrieved instead of all of them. A system that finds one of three relevant documents at rank 1 would then score a perfect 1.",
      lab: { view: "task-metrics", label: "Build a ranking", task: "Mark ranks 1, 2 and 9 relevant, then add one relevant document that was never retrieved. Which scores fall, and why doesn't the reciprocal rank move?" },
    },
    {
      heading: "Graded relevance: nDCG",
      paragraphs: [
        "Some passages answer the question outright and others only touch it. **Discounted cumulative gain** (Järvelin and Kekäläinen 2002) adds up each document's grade, divided by log₂(rank + 1): a document at rank 1 counts fully, at rank 3 it counts half. Dividing by the DCG of the **ideal ranking**, all judged documents sorted best first, gives **nDCG** between 0 and 1, comparable across questions with different numbers of relevant documents.",
        "The ideal ranking is built from every judged document, including those the system never retrieved. That's what makes a missed document cost something. A widely used variant gives each document 2^grade − 1 instead of its grade, so a grade-2 document is worth three times a grade-1 one rather than twice. Libraries offer both, so check which one you're using before comparing numbers with someone else's.",
        "nDCG only differs from the binary scores when grades differ. With SQuAD's single gold paragraph per question, nDCG@10 is simply 1 / log₂(rank + 1) when the gold is in the top 10, and 0 otherwise.",
      ],
      formula: {
        expr: "DCG@K = Σ_{r=1..K} grade_r / log₂(r + 1)      nDCG@K = DCG@K / DCG@K of the ideal order",
        symbols: [
          { sym: "grade_r", meaning: "the judged grade of the document at rank r (0 if unjudged)" },
          { sym: "ideal order", meaning: "all judged grades for the question, highest first" },
        ],
        example: "Warsaw, graded: DCG = 1/log₂2 + 2/log₂3 = 2.262; ideal = 2 + 1/log₂3 + 1/log₂4 = 3.131; nDCG@10 = 0.722.",
      },
      mistake: "Building the ideal ranking only from the documents that were retrieved. A system that returns one partly relevant document and misses the best one would then score a perfect 1.",
      lab: { view: "task-metrics", label: "Build a ranking", task: "Put a grade-2 at rank 2 and a grade-1 at rank 1, then swap them. How much does nDCG change, and how much does average precision?" },
    },
    {
      heading: "Reading a result honestly",
      paragraphs: [
        "Every score needs a scale. A random order finds the gold paragraph in the top 10 for 10/343 = 2.9% of questions, and an oracle for all of them. The naive word-overlap ranker scores 0.942, near the oracle. That says as much about the test set as about the ranker: SQuAD's questions were written with the paragraph in view, and test sets built that way are known to favour word matching. Keep this in mind when lesson 3 compares dense retrieval with BM25 here.",
        "**Ties** need a rule fixed in advance. Shared-word counts are small integers, and the gold paragraph ties with at least one other paragraph in 175 of 500 questions. Breaking ties against or in favour of the gold moves hit@1 from 0.642 to 0.864. Scores with finer grain, such as BM25 in lesson 2, tie far less often.",
        "**Uncertainty**: 500 questions give recall@10 = 0.942 a 95% interval of 0.918–0.959. To compare two rankers, use a paired test on the same questions, as in Module 08 lesson 9; lesson 6 does this for hybrid search. And **read the misses**: in 32 questions a paragraph holding an answer's text outranks the gold one, and some of those, like Warsaw ¶3, are right answers that the judgments missed.",
      ],
      mistake: "Reporting one number with no baseline, no tie rule and no interval. \"Recall@10 = 0.94\" means little until you know a random order gets 0.03, the tie rule could move it ±0.04, and 500 questions only pin it to about ±0.02.",
      lab: { view: "task-rankers", label: "Four rankers", task: "Set K = 1 and switch the tie rule between “against the gold” and “for the gold”. Is the gap bigger or smaller than the 95% interval?" },
    },
  ],
  guided: "Before opening **Four rankers**, predict recall@10 for a random order over 343 paragraphs and for the word-overlap ranker. Then check both, and explain why the word ranker does so well on this particular test set.",
  build: {
    id: "m09-search-task",
    title: "Score a ranking against judgments",
    packages: [],
    data: "m09",
    parts: [
      part("search-task", "p1", "Write recall@K, precision@K, the reciprocal rank and average precision for one ranking.", ["`set(ranking[:k]) & set(relevant)` is the relevant part of the top k.", "Ranks start at 1: `enumerate(ranking, start=1)`.", "AP divides by ALL relevant documents, so a missed one adds 0 but still counts."]),
      part("search-task", "p2", "Write DCG and nDCG@K for graded judgments.", ["The discount at rank r is `math.log2(r + 1)`.", "The ideal ranking sorts ALL judged grades, not just the retrieved ones."]),
      part("search-task", "p3", "Build the word-overlap ranker and score it on all 500 questions.", ["Score = `len(q & w)` for each paragraph's word set `w`.", "Sort with `key=lambda i: (-scores[i], POS[i])` so ties follow the fixed shuffle.", "`evaluate` averages `recall_at_k` and `reciprocal_rank` over `DATA[\"queries\"]`, judged by `{q[\"gold\"]}`."]),
    ],
  },
  local: [localListing("overlap-ranx", "The same ranker on all of SQuAD 2.0 dev, scored by ranx", ["ranx"])],
  checks: [
    { id: "m09-st-precision", prompt: "Every question in a test set has exactly one relevant document. A ranker scores precision@10 = 0.1. What do you know?", options: ["It is a poor ranker", "It found the relevant document in the top 10 for every question: 0.1 is the best possible", "It found 10% of relevant documents", "Precision is undefined with one relevant document"], correctIndex: 1, explanation: "With one relevant document, at most 1 of the 10 results can be relevant, so precision@10 can't exceed 0.1. Recall@10 = 1 says the same thing more clearly." },
    { id: "m09-st-ap", prompt: "A question has 3 relevant documents. The system retrieves one, at rank 1, and misses the other two. What is its average precision?", options: ["1.0", "1/3", "0.5", "0"], correctIndex: 1, explanation: "Precision at rank 1 is 1, and the two missed documents add 0. AP divides by all 3 relevant documents: 1/3. Dividing by the retrieved relevant documents would wrongly give 1." },
    { id: "m09-st-ties", prompt: "Your ranker's scores are small whole numbers. Why can't you report its hit@1 without saying how ties are broken?", options: ["Ties are rare and don't matter", "When the gold document ties with others, the tie rule decides its rank: here it moves hit@1 from 0.642 to 0.864", "Ties only affect nDCG", "Libraries always break ties the same way"], correctIndex: 1, explanation: "The gold paragraph ties with another in 175 of our 500 questions. Fix the rule in advance (a fixed shuffle here) and report it." },
  ],
  oneSentence: "Measure search against judged questions: recall@K for whether the answer reaches the prompt, MRR and nDCG for how high it sits, always next to a random baseline, with the tie rule fixed and an interval, and read the misses because judgments are incomplete.",
  deeper: [
    { label: "Järvelin & Kekäläinen 2002, Cumulated gain-based evaluation of IR techniques", url: "https://doi.org/10.1145/582415.582418", adds: "Where DCG and nDCG come from, and why graded relevance needs them." },
    { label: "Buckley & Voorhees 2004, Retrieval evaluation with incomplete information", url: "https://doi.org/10.1145/1008992.1009000", adds: "What unjudged documents do to MAP and other scores, and a measure (bpref) built to cope." },
    { label: "Lee, Chang & Toutanova 2019, Latent Retrieval for Weakly Supervised Open Domain QA", url: "https://arxiv.org/abs/1906.00300", adds: "Why questions written while reading the passage, as in SQuAD, favour word-matching retrieval." },
  ],
};
