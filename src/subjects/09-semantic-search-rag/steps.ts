import type { LessonStep } from "../../core/types";

/** Curriculum v2, Module 09 (plan: docs/research/module09-coverage.md). Every step is a deep lesson on the SQuAD 2.0
 *  subset in data/squad.json; lessons are added here as they are built. */
export const steps: LessonStep[] = [
  {
    id: "search-task",
    deep: true,
    title: "What search is measured on",
    summary: "A search system returns a ranking. Measure it against judged questions with recall@K, MRR and nDCG, next to a random baseline, and read what the judgments missed.",
    body: [
      "Our test collection is 343 Wikipedia paragraphs and 500 SQuAD questions, each judged by the paragraph it was written from. **Recall@K** says whether the answer reaches the prompt; **MRR** and **nDCG** say how high it sits.",
      "A ranker that only counts shared words finds the gold paragraph in the top 10 for 94.2% of questions (random: 2.9%), because SQuAD's questions reuse the paragraph's words. Breaking its ties differently moves that from 89.8% to 98.4%.",
    ],
    tryIt: "Open the Warsaw question: the top paragraph answers it, but SQuAD's judgment calls it a miss.",
    keyTakeaway: "Report recall@K and MRR with a baseline, a fixed tie rule and an interval, and read the misses: judgments are incomplete.",
    callout: "MRR = mean of 1 / rank of the first relevant document",
    view: "task-ranking",
  },
  {
    id: "bm25",
    deep: true,
    title: "BM25: lexical search done properly",
    summary: "Weight rare words up, let repeats count with diminishing returns, and stop long paragraphs winning by length. Build BM25 from an inverted index and measure each idea.",
    body: [
      "**idf** weights each shared word by how rare it is; **k1** lets repeated words count, but less each time; **b** divides by paragraph length. On our 500 questions they take MRR from word overlap's 0.791 to 0.841, 0.850 and 0.874.",
      "BM25 beats word overlap at rank 1 on 69 questions and loses on 12 (McNemar p = 7.0e-11). Tuning k1 and b on half the questions gains 0.001 on the other half. What it can't fix: *Norman* against *Normans*.",
    ],
    tryIt: "Type your own query and drag k1 and b: watch which paragraph comes first and why.",
    keyTakeaway: "BM25 = Σ idf × saturated tf ÷ length; start from k1 = 1.2, b = 0.75, compare rankers question by question, and tune only on held-out data.",
    callout: "Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))",
    view: "bm25-terms",
  },
  {
    id: "dense",
    deep: true,
    title: "Dense retrieval: search by meaning",
    summary: "Embed every paragraph once, embed the question, rank by cosine. Measure it against BM25 question by question: where meaning wins, where exact words win, and what dense search gets wrong.",
    body: [
      "A **bi-encoder** (MiniLM) turns each paragraph into a vector ahead of time; a search embeds the question and takes 343 dot products. It finds *Norman* in a paragraph that only says *Northman*: rank 1, where BM25 had 305.",
      "On SQuAD BM25 still wins (MRR 0.874 vs 0.804; McNemar p = 3.5e-06), because the questions were written while reading the paragraph. On questions sharing under a third of their words dense search scores 0.564 against 0.238. It always returns something, even for unanswerable questions, and reads only 256 word pieces.",
    ],
    tryIt: "Pick a question, compare the two top-5 lists, then type a query of your own that shares no word with the paragraph you want.",
    keyTakeaway: "Dense retrieval matches meaning and BM25 matches words; they fail on different questions, so measure both on your own queries, question by question.",
    callout: "score(q, d) = cos(q, d) = q · d  (unit vectors)",
    view: "dense-search",
  },
  {
    id: "chunking",
    deep: true,
    title: "Chunking long documents",
    summary: "Cut whole articles into chunks: fixed windows, overlap, sentences, paragraphs, titles. Judge a chunk by whether it holds the answer, and compare settings at the word budget a prompt can hold.",
    body: [
      "One vector per article finds the right article but can't deliver the answer: the smallest is 2,322 words, and MiniLM reads about 194. Chunk it. Without overlap, 64-word chunks cut 10 answers in two; 25% overlap fixes all of them and finds 43 more answers within 512 words (p = 0.00015).",
      "By hit@5 the biggest chunks look best, because five of them are more text. At a fixed 512-word budget small overlapping chunks lead (dense 0.914) and 256-word chunks fall to 0.682. SQuAD's own paragraphs are as good as any (p = 0.13); titles in front made no difference here.",
    ],
    tryIt: "Find the boundary that cuts the norm question's answer, fix it with overlap, then switch the measure from hit@5 to a 512-word budget and watch the winner change.",
    keyTakeaway: "Chunk to what your embedding model reads whole, keep answers whole with overlap or sentence boundaries, and compare chunkings at a fixed budget, question by question.",
    callout: "step = round(size · (1 − overlap)); compare within B words, not top k chunks",
    view: "chunk-view",
  },
  {
    id: "vector-index",
    deep: true,
    title: "Vector indexes: exact and approximate search",
    summary: "Exact search scores every vector, which stops scaling at millions. Walk an HNSW graph instead, measure what it misses against exact search, and see why filters break naive indexes.",
    body: [
      "**HNSW** links each vector to a few neighbours and searches by walking towards the question, keeping the **ef** best found so far. On our 343 paragraphs, M = 8 and ef = 10 find 94.4% of the exact top 10 in 83 comparisons; ef = 32 finds 99.4% in 150.",
      "Measure an index against exact search, then ask what its misses cost: the gold paragraph reaches the top 10 for 92.6% at ef = 10 against 96.2% for exact search. Filters are the trap: with a random 10% allowed, searching and then filtering returns 0.86 results out of 10.",
    ],
    tryIt: "Walk the norm question with ef = 1 and watch greedy search stop at a local best; raise ef until it finds the nearest paragraph.",
    keyTakeaway: "Tune an approximate index by recall against exact search at the cost you can afford, check what its misses cost your answers, and handle selective filters with exact search of the allowed vectors.",
    callout: "recall@10 = |HNSW top 10 ∩ exact top 10| / 10",
    view: "index-walk",
  },
  {
    id: "hybrid",
    deep: true,
    title: "Hybrid search: fusing BM25 and dense",
    summary: "BM25 and dense search miss different questions. Fuse them by a weighted sum of rescaled scores or by reciprocal rank fusion, choose the weight on held-out questions, and test the gain paired by question.",
    body: [
      "Adding raw scores is just BM25: its scores (median top 16) swamp cosines below 0.85. Rescale each ranker's scores per question first, by **min-max** or **z-score**, then weight them: at α = 0.5 hit@1 rises from BM25's 0.822 to 0.86 (21 questions gained, 2 lost, p = 0.000066).",
      "**Reciprocal rank fusion** adds 1/(k + rank) from each ranker and needs no scores. With k = 60 it gets the most gold paragraphs into the top 10 (0.990) but fewer at rank 1 (0.792), because ranks can't show how clearly BM25's first place led.",
    ],
    tryIt: "Fuse the Acre question by RRF, then by z-score, and see which paragraph comes first in each.",
    keyTakeaway: "Rescale before you add, choose the weight on questions you don't report on, and test the fused ranking against the best single ranker paired by question.",
    callout: "fused = α · norm(dense) + (1 − α) · norm(BM25)",
    view: "hybrid-scores",
  },
];
