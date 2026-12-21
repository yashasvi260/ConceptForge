# Module 09 coverage checklist (Semantic Search and RAG)

Status: **approved 2026-12-16.** Decisions are recorded at the end. Nothing is built yet: the
module has a track entry (`09-semantic-search-rag` in `src/core/track.ts`) and no subject folder.

Checked against the owner's reference book (*Hands-On Large Language Models*, ch. 8, in git-ignored `reference/`) as a
**topic checklist only**: no text, figures, code or example data is taken from it. Facts go in `docs/research/` with
their primary sources, checked against the papers' own text.

## The book's chapter vs the curriculum entry

| Topic in the book (ch. 8) | Curriculum (docs/curriculum.md) | Planned lesson |
| --- | --- | --- |
| Overview: dense retrieval, reranking, RAG as three uses of language models in search | yes | 1 `search-task` |
| Retrieval evaluation: archive, queries, relevance judgments; average precision, MAP | Recall@K, MRR, NDCG | 1 `search-task` (all five metrics, built by hand) |
| Lexical search (BM25) as the baseline the book compares against | BM25 from scratch | 2 `bm25` |
| Dense retrieval: embed chunks and queries, nearest neighbours by similarity | dense search | 3 `dense` |
| Caveats of dense retrieval: always returns something, misses exact terms, domain shift | partly | 3 `dense` |
| Chunking long texts: one vector per document vs many; chunk size, overlap, context around a chunk | chunking strategies | 4 `chunking` |
| Nearest-neighbour search vs vector databases (exact, approximate) | exact vs HNSW / ANN, metadata filters | 5 `vector-index` |
| (not in the book) | hybrid fusion (RRF) | 6 `hybrid` |
| Reranking: a cross-encoder scores query and document together (monoBERT) | bi- vs cross-encoder reranking | 7 `rerank` |
| Fine-tuning embedding models for retrieval | (Module 12) | link only, from 3 and 7 |
| Advanced RAG: query rewriting, multi-query, multi-hop, query routing, agentic RAG | query rewriting | 8 `query-rewrite` (agentic RAG links to Module 10) |
| From search to RAG: the grounded prompt; RAG with local models | grounded generation with citations | 9 `grounded-answers` |
| RAG evaluation: fluency, perceived utility, citation recall and precision, faithfulness, answer relevance | faithfulness checks | 9 `grounded-answers` |

## Added beyond the book (primary sources, to collect)

- BM25's parameters k1 and b, and why term frequency saturates (Robertson & Zaragoza 2009, "The Probabilistic
  Relevance Framework: BM25 and Beyond") → 2.
- Dense passage retrieval with a bi-encoder (Karpukhin et al. 2020, DPR); BEIR's finding that BM25 is a strong baseline
  out of domain (Thakur et al. 2021) → 3.
- HNSW (Malkov & Yashunin 2016/2018): layers, M, efSearch, the recall vs speed trade-off; filtered search → 5.
- Reciprocal rank fusion (Cormack, Clarke & Büttcher 2009; k = 60) → 6.
- Cross-encoder reranking (Nogueira & Cho 2019, monoBERT) → 7.
- HyDE (Gao et al. 2022), query rewriting for RAG (Ma et al. 2023) → 8.
- Lost in the middle: where the right passage sits in the prompt matters (Liu et al. 2023); evaluating
  verifiability and citations (Liu, Zhang & Liang 2023; Gao et al. 2023, ALCE) → 9.
- Measuring retrieval with intervals and paired tests, carried over from Module 08 lesson 9 → every lesson.

## Proposed lessons (9, the deep format)

| # | id | Build it (Python, in the browser) | Measured on |
| --- | --- | --- | --- |
| 1 | `search-task` | Recall@K, precision@K, MRR, AP/MAP and nDCG from a ranked list and judgments | a toy ranking, then the real query set with a random and an oracle ranker |
| 2 | `bm25` | tokenise, inverted index, BM25 scores; sweep k1 and b | all queries: Recall@K and MRR with intervals |
| 3 | `dense` | cosine top-k over precomputed vectors; compare with BM25 per query | where each wins: exact names and numbers vs paraphrase |
| 4 | `chunking` | fixed, sentence and overlapping chunkers; one vs many vectors per document | answer-containing chunk retrieved, by chunk size and overlap |
| 5 | `vector-index` | exact search, then a small HNSW-style graph search; pre- vs post-filtering | recall@10 and comparisons per query vs exact search |
| 6 | `hybrid` | min-max and z-score fusion, then RRF | BM25, dense, fused: paired comparison (McNemar on hit@K) |
| 7 | `rerank` | rerank the top 50 by cross-encoder scores; depth vs cost | MRR and nDCG before and after, scores per pair |
| 8 | `query-rewrite` | multi-query fusion, HyDE-style expansion, simple routing | recorded rewrites (if recording) or cited results |
| 9 | `grounded-answers` | build a cited prompt; check citations and quoted spans against the context | answerable vs unanswerable questions: answer, refuse, cite |

## Data (to decide)

The module needs a corpus with labelled queries (relevance judgments), small enough to ship to the browser, under a
licence that allows it. Candidates:

1. **SQuAD 2.0 dev (CC BY-SA 4.0), a subset of its Wikipedia articles** (recommended). Real crowd-written questions,
   each tied to its gold paragraph and an answer span, plus questions written to have no answer in the text. A
   retrieved chunk is a hit when it contains the answer span: that scores any chunk size (lesson 4) without new
   judgments, and the unanswerable questions test refusing (lesson 9). Caveat to teach, not hide: the questions were
   written while reading the paragraph, so they share its words, which favours BM25. Share-alike: the data file in the
   repo carries the licence and attribution.
2. **BANKING77 test queries + a help centre we write (one article per intent)**. Continues Modules 06–07 and the banking
   theme of the capstone; the queries are real and the intent gives the judgment. But we would write the documents, so
   we set the difficulty (Module 06's hand-written tickets scored 20/20 and taught nothing), and there is one relevant
   document per query and no answer spans.
3. **A BEIR set (e.g. SciFact, NFCorpus)**. Standard graded judgments for nDCG, but specialist text (science, nutrition)
   and licences need checking (SciFact is CC BY-NC).

## Models and recordings (to decide)

- Embeddings: all-MiniLM-L6-v2 (Modules 06–07) and/or bge-small-en-v1.5, computed in Docker with pinned packages and
  shipped as vectors, as in Module 07. Cross-encoder scores for lesson 7: cross-encoder/ms-marco-MiniLM-L-6-v2,
  computed the same way. These are deterministic computations, not generation recordings.
- Generation (lessons 8–9): Module 08 used no new recordings. Here grounded answers are the point of lesson 9, so the
  options are (a) record gemma4:12b and qwen2.5-coder:1.5b at temperature 0 on the same retrieved contexts (Ollama at
  the Windows host IP), or (b) no recordings: build the checks on hand-made answers, labelled as such, and cite
  published RAG results.

## Decisions (owner, 2026-12-16)

1. Data set: **SQuAD 2.0 dev, a subset of its Wikipedia articles** (CC BY-SA 4.0; the data file carries the licence
   and attribution). The word-overlap bias towards BM25 is taught, not hidden.
2. Recordings for lessons 8–9: **none**, as in Module 08. Checks run on hand-made answers labelled as such; effects on
   answers are cited published results. Embedding and cross-encoder scores are still computed (deterministic, not
   generation recordings).
3. The 9 lessons above: **approved as drafted**.

## Build status

- **Lesson 1 `search-task` built (2026-12-16).** Data: `scripts/make-m09-squad-data.mjs` (the SQuAD subset: 10 articles,
  343 paragraphs, 500 answerable + 100 unanswerable questions, seeds 9/99/999) and `scripts/make-m09-lesson-data.py`
  (stdlib only: judgments, a naive word-overlap ranker, ties broken by one fixed shuffle, seed 9). Added beyond the
  draft: the word-overlap ranker as a third ranker between random and the oracle (it sets up BM25), and a graded
  judgment we construct (gold paragraph 2, any other paragraph holding an answer's text 1), labelled as ours.
  Findings used in the lesson: word overlap reaches recall@10 0.942 (95% Wilson 0.918–0.959) and hit@1 0.708; the tie
  rule alone moves recall@10 0.898–0.984 and hit@1 0.642–0.864 (gold tied in 175 of 500); in 32 questions a paragraph
  holding an answer outranks the gold one, some of them correct but unjudged (Warsaw ¶3). "Run it locally": the same
  ranker on all of SQuAD 2.0 dev scored with ranx 0.3.21 (MAP = MRR = 0.780). Sources for lesson 1: Järvelin &
  Kekäläinen 2002 (nDCG), Buckley & Voorhees 2004 (incomplete judgments), Lee, Chang & Toutanova 2019 (SQuAD's
  word-overlap bias for retrieval).
- **Lesson 2 `bm25` built (2026-12-16).** BM25 with Lucene's idf and the classic (k1 + 1) factor, each distinct query
  word once, computed as idf × (tf part) everywhere so exact ties stay exact (the k1 = 0 row moved 0.840 → 0.841 when
  this was fixed). Measured on the 500 questions: word overlap MRR 0.791 → + idf (k1 = 0) 0.841 → + tf (k1 1.2, b 0)
  0.850 → + length (b 0.75) 0.874; hit@1 0.822; gold ties 4 (vs 175). Paired vs word overlap: hit@1 69 vs 12,
  exact McNemar p = 7.0e-11. Tuned on half A over a 10 × 5 grid: k1 1.5, b 0.75 gives 0.865 on half B vs the
  defaults' 0.864. A crude plural fix lowers MRR to 0.872. 16 questions miss the top 10, mostly vocabulary mismatch.
  Our scores equal bm25s 0.2.14 (method lucene) × (k1 + 1) on all 500 top scores; "Run it locally" runs bm25s on all
  of SQuAD dev (MRR 0.863 Lucene idf, 0.864 Robertson idf, 0.856 with b = 0). Sources: Robertson & Zaragoza 2009,
  Manning et al. IR book §11.4.3. The labs compute BM25 live in JS, pinned to the Python ranks for all 500 questions.
- **Lesson 3 `dense` built (2026-12-18).** Vectors: `scripts/make-m09-embeddings.mjs` embeds all 343 paragraphs, 500
  questions and 100 unanswerable questions with the site's own all-MiniLM-L6-v2 (q8, transformers.js), one text at a
  time with the model card's 256-word-piece limit, exactly as the page embeds a typed query (a node test checks live
  embeddings against the stored ones, cosine > 0.995, same gold rank). Stored as int8 codes with one scale per vector:
  that moves the gold rank of 3 of 500 questions against unrounded vectors (one global scale moved 8). Batching
  embeddings pads shorter texts and shifts the q8 output, so everything embeds one text at a time. Measured on the 500
  questions: dense MRR 0.804, hit@1 0.716, recall@10 0.962 against BM25's 0.874 / 0.822 / 0.968; paired, dense ahead
  on 62 and BM25 on 107; hit@1 38 vs 91, exact McNemar p = 3.5e-06. The better of the two per question reaches
  recall@10 0.992 (sets up lesson 6). By word overlap with the gold paragraph: under 1/3 of the question's words
  (31 questions) dense 0.564 vs BM25 0.238; 2/3 or more (281) 0.832 vs 0.958; questions with a number (57) 0.851 vs
  0.953. Unanswerable: median top cosine 0.515 vs 0.603 answerable, AUC 0.665, source paragraph ranked 1st for 60 of
  100; refusing half of them also refuses 135 of 500 answerable. Truncation: 23 paragraphs over 256 word pieces (max
  735), 35 questions with a cut gold paragraph, 2 answers past the cut. A misspelt *Bismark* (bis ##mark) puts the gold
  paragraph 38th; *Bismarck* 3rd (pinned by the live-model test). "Run it locally": sentence-transformers 6.2.0 on all
  of SQuAD 2.0 dev: MiniLM MRR 0.762, bge-small-en-v1.5 0.799 (0.800 with its query instruction), all below bm25s'
  0.863 from lesson 2. Sources, checked against the PDFs' text: Reimers & Gurevych 2019 (65 hours with BERT vs ~5
  seconds with SBERT for 10,000 sentences), Karpukhin et al. 2020 (Table 2: SQuAD top-20 BM25 68.8 vs DPR 63.2; "high
  lexical overlap ... gives BM25 a clear advantage"), Thakur et al. 2021 ("BM25 is a robust baseline"). The labs rank
  with the stored vectors in JS, pinned to the Python ranks for all 500 questions; a typed query loads MiniLM only
  when asked.
- **Lesson 4 `chunking` built (2026-12-18).** The 10 articles become long texts (paragraphs joined by a newline,
  2,322–6,172 words, 40,681 in all) and the data script cuts them: fixed windows of 32/64/128/256 words with 0/25/50%
  overlap, whole sentences packed up to 64/128/256 words (naive splitter: *St.*, *U.S.*, *e.g.* end sentences),
  SQuAD's paragraphs, whole articles; the title in front of each chunk for fixed 64/0, fixed 128/0 and paragraphs.
  A chunk is a hit when it holds a whole answer at its position (article character offsets). Pipeline: the data script
  writes `.cache/m09-chunks.json`; `scripts/make-m09-chunk-vectors.mjs` embeds every chunk and question with the site's
  MiniLM (one text at a time) and writes each question's top 50 chunks per setting to `.cache/m09-chunk-rankings.json`;
  the data script, run again, scores them (BM25 is computed in the script). Only per-question results ship. Budget
  rule: chunks in rank order while the words stay within the budget; a chunk longer than the budget never fits (an
  earlier "at least one chunk" rule credited whole articles at 128 words and was dropped). Findings: whole articles,
  right article first BM25 0.946 / dense 0.780, but 0 answers within 1,024 words. Answers cut without overlap: 23 at
  32 words, 10 at 64, 5 at 128, 2 at 256; 0 with any overlap or with sentences. hit@5 favours big chunks (dense best:
  whole articles 0.962); within 512 words small overlapping chunks lead (dense 32/50 0.920, 64/25 0.914; 256/0 0.682,
  156 of its 165 chunks longer than MiniLM reads). Paired at 512 words (dense): 64/25 vs 64/0 43–14, p = 0.00015;
  vs SQuAD paragraphs 33–21, p = 0.13 (not significant); vs 256/0 126–10. Title in front: no consistent effect
  (MRR 0.660→0.672, 0.706→0.695, 0.804→0.793). "Run it locally" (sentence-transformers, all 35 dev articles, 5,928
  questions): within 512 words 64/25 0.883, 64/0 0.840, 128/0 0.795, 256/0 0.632, paragraphs 0.854. Sources checked
  against the PDFs: Karpukhin et al. 2020 (disjoint 100-word passages, title prepended), Lewis et al. 2020 (disjoint
  100-word chunks).
- **Lesson 5 `vector-index` built (2026-12-18).** The data script builds HNSW graphs over the 343 paragraph vectors
  (Malkov & Yashunin, Algorithms 1, 2 and 4: mL = 1/ln(M), 2M links on layer 0, the neighbour heuristic,
  efConstruction 40, levels from a seeded RNG) for M = 2, 4, 8, 16, searches them with ef 10–128, and ships levels,
  links and a PCA map (68 KB). Cosines are summed in a plain loop in the same order as `data/vectorIndex.ts`, so the
  browser walks the same graph to the same totals (pinned in labs.test.tsx). Cost is counted in comparisons
  (similarities computed). Findings: M = 8, ef = 10: 94.4% of the exact top 10 in 83 comparisons (exact 343); ef = 32
  99.4% in 150. Gold in the top 10: 92.6% at ef = 10, 95.8% at 32, 96.2% (= exact) from 64. M = 16 behaves like M = 8:
  the heuristic keeps about 8 links on layer 0 either way. Greedy (ef = 1) finds the nearest for 304 of 500 (M = 8).
  Filters (M = 8, k = 10): own article (about 10%, correlated with the question) post-filter returns 8.3/10 at ef = 10;
  a random 10% 0.86 (8.58 at ef = 100, 279 comparisons); a random 3% 0.28. Walking through all and keeping the
  allowed fills the top 10 but scores 360 per question at 3%; walking only the allowed gets stranded (0.37). Exact
  pre-filtering: always 10, one comparison per allowed paragraph. "Run it locally" (faiss-cpu 1.16.1, MiniLM, all
  20,239 SQuAD 2.0 train + dev paragraphs, 5,928 dev questions): HNSW M = 16 ef 64 recall@10 0.974 in 701
  comparisons (exact 20,239); IVF 128 lists nprobe 16 0.948 in 2,755. Sources checked against the PDFs: Malkov &
  Yashunin (mL, Mmax0 = 2M, M 5–48, heuristic), Douze et al. 2024 (IVF cost K + P·N/K, minimum at √(P·N)), Patel et
  al. 2024 ACORN (pre-filtering exact and linear in the allowed set; post-filtering must widen its search and suffers
  at low correlation; ACORN falls back to pre-filtering for selective predicates).
- **Lesson 6 `hybrid` built (2026-12-20).** The data script fuses BM25 (lesson 2) and dense cosines (the plain-loop
  `IX_QD` of lesson 5) per question: a weighted sum α · norm(dense) + (1 − α) · norm(BM25) with raw, min-max or
  z-scored scores (over all 343, or over each ranker's top 10/50/100), α from 0 to 1 in steps of 0.05, and RRF with
  k ∈ {0, 1, 5, 10, 20, 60, 100, 1000}. Means and spreads are summed in plain loops (Python's `sum()` compensates), so
  `data/hybrid.ts` reproduces every gold rank for every weight and k (pinned in labs.test.tsx). Ships sums per half and
  the gold ranks of six rankings (20 KB). Findings: each question's top BM25 score 4.37–63.76 (median 16.09), top
  cosine 0.205–0.847. At α = 0.5: raw MRR 0.879 (hit@1 0.828, ≈ BM25's 0.874 / 0.822), min-max 0.909 (0.858), z-score
  0.911 (0.86); RRF k = 60 0.870, hit@1 0.792, hit@10 0.990 (ceiling, the better ranker per question: 0.934 / 0.898 /
  0.992). Tuned on half A: min-max α 0.55, z-score 0.65, raw 0.95; on half B 0.894 / 0.895 / 0.891, equal to α = 0.5
  for the rescaled sums (BM25 0.864, RRF 0.855). Paired vs BM25: z-score hit@1 21–2 (p = 6.6e-5), hit@10 9–0; RRF
  hit@1 25–40 (p = 0.082), hit@10 11–0 (p = 0.00098). RRF's loss is ranks hiding margins: Acre question, gold BM25 1st
  (17.27 vs 10.69) and dense 5th loses to a paragraph 2nd and 1st (1/62 + 1/61 > 1/61 + 1/65); z-score keeps it 1st.
  No fusion rescues the Norman question (BM25 0, rank 305; dense 1st; fused 19th–53rd). Rescaling over each ranker's
  top 10 only: min-max MRR 0.887; from top 50 up ≈ full. "Run it locally" (bm25s, MiniLM, ranx 0.3.21 `fuse` and
  `optimize_fusion`, top 100 from each, all 1,204 dev paragraphs, 5,928 questions): BM25 MRR 0.862, dense 0.762,
  min-max 0.889, z-score 0.893, RRF 0.841; tuned on half A, z-score 0.900 on half B vs BM25 0.873; vs BM25 at hit@1
  z-score 354–161 (p = 1.1e-17), RRF 394–680 (p = 2.2e-18). Sources checked against the PDFs: Cormack, Clarke &
  Büttcher 2009 (k = 60 "fixed during a pilot investigation", "the choice was not critical", 30 runs fused), Bruch,
  Gai & Ingber 2023 (convex combination beats RRF in and out of domain, RRF sensitive to its parameters, normalisation
  choice matters little, α sample-efficient).
