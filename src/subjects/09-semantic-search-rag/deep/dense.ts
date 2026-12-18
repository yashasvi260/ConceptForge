import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const dense: DeepLesson = {
  why: [
    "BM25 only sees spelling. It put the right paragraph 305th for *What is the original meaning of the word Norman?*, because the paragraph says *Normans*, *Northman* and *Norseman* but never *norman*. Synonyms, other word forms and paraphrases all score zero, however obvious the match is to a reader.",
    "**Dense retrieval** compares meaning instead. A sentence-embedding model (Module 06) turns every paragraph into a vector once, ahead of time. At search time it turns the question into a vector and ranks paragraphs by **cosine similarity**. Texts that mean similar things land close together even when they share no word. Most RAG systems retrieve this way, with a vector database (lesson 5) holding the paragraph vectors.",
    "This lesson searches our 343 paragraphs with all-MiniLM-L6-v2, the same model this page runs in your browser, and measures it against BM25 on the same 500 questions, question by question. The result isn't the one the hype suggests. On SQuAD, BM25 wins overall, and the reason matters: the questions were written by people reading the paragraph. Dense search wins exactly where the words differ. It also has failures of its own: it always returns something, and it reads only the start of a long paragraph.",
  ],
  worked: [
    { kind: "text", text: "Every paragraph and question was embedded with MiniLM (384 numbers, unit length). For one question, the search is 343 dot products and a sort. On all 500 questions, against lessons 1 and 2:" },
    {
      kind: "table",
      caption: "Dense against BM25 on 500 questions",
      columns: ["ranker", "hit@1", "recall@10", "MRR"],
      rows: [
        ["word overlap (lesson 1)", 0.708, 0.942, 0.791],
        ["BM25 (lesson 2)", 0.822, 0.968, 0.874],
        ["dense: all-MiniLM-L6-v2, cosine", 0.716, 0.962, 0.804],
        ["the better of BM25 and dense, per question (not a real ranker)", 0.898, 0.992, 0.934],
      ],
      source: "worked/dense.py",
    },
    { kind: "text", text: "Dense search is a long way behind BM25 at rank 1 and close to it by rank 10. The last row is the interesting one: if you could pick the better of the two for each question, only 4 questions would miss the top 10. They fail on different questions. Here are the biggest disagreements each way:" },
    {
      kind: "table",
      caption: "Where the two disagree most",
      columns: ["question", "gold paragraph", "BM25 rank", "dense rank"],
      rows: [
        ["What is the original meaning of the word Norman?", "Normans ¶3", 305, 1],
        ["How was this possible", "Packet switching ¶11", 151, 21],
        ["What modern city is located on the original Huguenot colony?", "Huguenot ¶5", 74, 4],
        ["What years did this occupation take place?", "Huguenot ¶25", 3, 52],
        ["What are some of scientists arguments?", "Amazon rainforest ¶4", 1, 45],
        ["Who influenced Bismark besides his neighbors?", "Imperialism ¶29", 1, 38],
      ],
      source: "worked/dense.py",
    },
    { kind: "text", text: "Dense wins when the meaning is there but the words aren't: *Norman* against *Northman*, *modern city* against *what is today Cape Town*. BM25 wins when a rare word pins the paragraph down, even inside a vague question: *occupation* and *scientists* are enough for BM25, while their vectors drift towards other topics. A misspelt name (*Bismark*) doesn't stop BM25, which still matches *influenced* and *neighbors*. Is the overall difference real? Question by question:" },
    {
      kind: "table",
      caption: "Dense against BM25, question by question",
      columns: ["outcome", "questions"],
      rows: [
        ["gold ranked higher by dense", 62],
        ["gold ranked higher by BM25", 107],
        ["same rank", 331],
        ["right at rank 1 only with dense", 38],
        ["right at rank 1 only with BM25", 91],
        ["exact McNemar p for hit@1", "3.5e-06"],
      ],
      source: "worked/dense.py",
    },
    { kind: "text", text: "That's real: 91 against 38 is very unlikely if the two were equally good. So where does each win? Split the questions by how many of their words appear in the gold paragraph:" },
    {
      kind: "table",
      caption: "Who wins where (MRR)",
      columns: ["questions", "how many", "BM25", "dense"],
      rows: [
        ["under 1/3 of its words are in the gold paragraph", 31, 0.238, 0.564],
        ["1/3 to 2/3", 188, 0.854, 0.803],
        ["2/3 or more", 281, 0.958, 0.832],
        ["question contains a number", 57, 0.953, 0.851],
      ],
      source: "worked/dense.py",
    },
    { kind: "text", text: "Dense search more than doubles BM25's MRR when the question shares few words with its paragraph. But 281 of the 500 questions share two-thirds of their words or more, because SQuAD's annotators wrote them while looking at the paragraph. On those, exact matching is hard to beat. Real users don't know which words the document uses, so their questions look more like the first row than SQuAD's do." },
    {
      kind: "table",
      caption: "Unanswerable questions still get an answer",
      columns: ["measure", "value"],
      rows: [
        ["median top cosine, answerable questions", 0.603],
        ["median top cosine, unanswerable questions", 0.515],
        ["unanswerable: the paragraph it was written from ranks 1st", "60 of 100"],
        ["refuse below 0.515 (half the unanswerable): answerable refused too", "135 of 500"],
        ["chance that an answerable question's top score beats an unanswerable one's (AUC)", 0.665],
      ],
      source: "worked/dense.py",
    },
    { kind: "text", text: "Search always returns a top paragraph, whether or not it holds an answer. The top cosine is a bit lower for SQuAD's 100 unanswerable questions, but the two groups overlap heavily: a cut-off that turns away half the unanswerable questions also turns away 135 answerable ones. Lesson 9 deals with this at the answer stage. Last, the model's input limit:" },
    {
      kind: "table",
      caption: "What the 256-word-piece limit cuts",
      columns: ["measure", "value"],
      rows: [
        ["paragraphs longer than 256 word pieces", "23 of 343"],
        ["longest paragraph, word pieces", 735],
        ["questions whose gold paragraph is cut", 35],
        ["… whose answer starts after the cut", 2],
        ["MRR on those questions: BM25 / dense", "0.734 / 0.764"],
      ],
      source: "worked/dense.py",
    },
    { kind: "text", text: "MiniLM reads at most 256 word pieces and silently drops the rest. Here that's mild: the cut falls after most answers, and only 2 start past it. With whole documents instead of paragraphs, most of the text would never be seen. That's lesson 4." },
  ],
  concept: [
    {
      heading: "A bi-encoder: one vector per text, compared by cosine",
      paragraphs: [
        "A **bi-encoder** encodes the question and each paragraph separately, with the same model, into fixed-length vectors. Relevance is then a cheap comparison of two vectors. The paragraph vectors don't depend on the question, so you compute them once and store them: here a 343 × 384 matrix. A search embeds one question and computes 343 dot products.",
        "That separation is the whole point. A model that reads the question and the paragraph together judges relevance better, but it has to run once per pair, for every query. Reimers and Gurevych (2019) measured the gap: finding the most similar pair among 10,000 sentences takes about 65 hours with BERT reading pairs and about 5 seconds with Sentence-BERT's separate vectors. Lesson 7 brings the pair-reading model back, as a reranker for the top few results.",
        "**Cosine similarity** compares directions, not lengths: cos(q, d) = q · d / (|q| |d|). MiniLM's vectors are normalised to length 1, so cosine is just the dot product, and one matrix-vector product scores every paragraph. Cosine runs from −1 to 1. Here most question–paragraph pairs score between −0.14 and 0.50 (median 0.03), and half the questions' best matches score between 0.51 and 0.68. The number only means something relative to other scores from the same model.",
      ],
      formula: {
        expr: "score(q, d) = cos(q, d) = Σ_j q_j · d_j   (q, d unit vectors)",
        symbols: [
          { sym: "q", meaning: "the question's vector: mean of MiniLM's word-piece vectors, scaled to length 1" },
          { sym: "d", meaning: "a paragraph's vector, computed once ahead of time" },
        ],
        example: "Norman question against Normans ¶3: 0.730, the highest of the 343; against Normans ¶1: 0.632.",
      },
      mistake: "Taking dot products of vectors that aren't unit length. Longer vectors then win regardless of direction. Our stored int8 codes have a different scale per vector: skip the normalisation and the rankings change.",
      lab: { view: "dense-search", label: "Dense against BM25", task: "Pick the Norman question. Where does each ranker put Normans ¶3? Then try your own query that shares no word with the paragraph you want." },
    },
    {
      heading: "What the vector keeps and what it loses",
      paragraphs: [
        "The question's vector is an average over its word pieces, after the model has mixed context into each one. It keeps the topic and the gist: *original meaning of the word Norman* lands next to a paragraph about where the name *Normans* comes from, though after stop words the two share no word at all. That's why dense search wins on the 31 questions that share under a third of their words with their paragraph (MRR 0.564 against BM25's 0.238).",
        "What gets averaged away is precision. A single rare word that decides relevance for BM25 is one word piece among many in the average. Names and numbers suffer most: on the 57 questions containing a number, BM25's MRR is 0.953 and dense search's 0.851. Vague questions are worse still. *What years did this occupation take place?* says little beyond *years* and *occupation*, and its vector sits nearer general paragraphs about imperialism than the Berlin one that mentions Napoleon's occupation.",
        "Spelling matters differently too. BM25 can't match *Bismark* to *Bismarck*, but it didn't need to: *influenced* and *neighbors* were enough. MiniLM's tokenizer splits the misspelt name into *bis* and *##mark*, and the gold paragraph falls to rank 38. Spell it *Bismarck* and it comes back to rank 3. Neither method is robust to everything, so measure on queries like your users'.",
      ],
      mistake: "Assuming dense retrieval understands exact identifiers: product codes, account numbers, rare names. A 384-number average blurs them. Keep a lexical ranker for those, or combine the two (lesson 6).",
      lab: { view: "dense-compare", label: "Who wins where", task: "Read the BM25-far-ahead list. How many of those questions are vague without their paragraph, or hinge on one rare word?" },
    },
    {
      heading: "Measured: on SQuAD, BM25 still wins",
      paragraphs: [
        "On our 500 questions dense search reaches MRR 0.804 against BM25's 0.874. At rank 1 they disagree on 129 questions, 91 to 38 in BM25's favour (exact McNemar p = 3.5e-06). On all of SQuAD 2.0 dev (1,204 paragraphs, 5,928 questions), the \"Run it locally\" listing gives MiniLM 0.762 and bge-small-en-v1.5, a small model trained for retrieval, 0.799. bm25s scored 0.863 on the same set in lesson 2.",
        "This matches the literature. In the DPR paper, a dense retriever trained for open-domain QA beat BM25 on four datasets but not on SQuAD (top-20 accuracy 63.2 against 68.8). Karpukhin et al. give the reason: annotators wrote questions after seeing the passage, so there's \"high lexical overlap\" that \"gives BM25 a clear advantage\". BEIR (Thakur et al. 2021) tested retrievers on 18 datasets they weren't trained on and found \"BM25 is a robust baseline\": many dense models fell below it out of domain.",
        "The lesson isn't that dense retrieval is worse. Its strength is paraphrase, and its weakness is exact terms and unfamiliar domains. The two fail on different questions: picking the better per question would leave only 4 of 500 outside the top 10. Combining them is lesson 6, and fine-tuning an embedding model on your own domain is Module 12.",
      ],
      mistake: "Judging a retriever on one benchmark and generalising. SQuAD favours lexical matching by construction; another set might favour dense search. Measure on your own queries, compared question by question.",
      lab: { view: "dense-compare", label: "Who wins where", task: "Compare the MRR rows. At what level of word overlap does the winner change? What does that predict for users who don't know the document's wording?" },
    },
    {
      heading: "Dense search always returns something",
      paragraphs: [
        "BM25 scores a paragraph 0 when it shares no word with the query. Dense search never does: every paragraph has a cosine, so there's always a top result with a respectable-looking score. SQuAD 2.0's unanswerable questions show the danger. They were written to look answerable from the same articles, and for 60 of 100 the paragraph each was written from ranks first. Its cosine is high because the topic matches, not because it holds an answer.",
        "Could a cut-off on the top cosine catch them? The median top score is 0.603 for answerable questions and 0.515 for unanswerable ones. The chance that a random answerable question scores above a random unanswerable one (the AUC) is 0.665, where 0.5 would be a coin toss. A cut-off that refuses half the unanswerable questions also refuses 135 of the 500 answerable ones.",
        "Similarity measures topic, not whether the text answers the question. Retrieval should hand on its best candidates. Deciding whether they actually answer is a later step: a reranker that reads question and passage together (lesson 7), or a model told to answer only from the context and to say when it can't (lesson 9).",
      ],
      mistake: "Treating a cosine threshold as a relevance test, for example \"anything above 0.5 is relevant\". The scale depends on the model and the collection, and here it barely separates answerable from unanswerable questions.",
      lab: { view: "dense-unanswerable", label: "Unanswerable questions", task: "Drag the cut-off until 80 of the 100 unanswerable questions are refused. How many answerable questions go with them?" },
    },
    {
      heading: "What the model reads, and what we stored",
      paragraphs: [
        "Every embedding model has an input limit. all-MiniLM-L6-v2's model card says text longer than 256 word pieces is truncated. Nothing warns you: the vector simply describes the first 256. Here 23 of 343 paragraphs are longer, up to 735 word pieces, and 35 questions have a cut gold paragraph. Only 2 of their answers start after the cut: the median answer starts 39% of the way into its paragraph. With long documents this becomes the main problem, and splitting documents into chunks (lesson 4) is the fix.",
        "The stored vectors are int8: 384 whole numbers from −127 to 127 per text, scaled back to unit length when used. That's a quarter of the memory of 32-bit floats. Compared with the unrounded vectors, it moves the gold paragraph's rank in 3 of 500 questions. Vector databases offer the same trade-off, and lesson 5 measures how far it can go.",
        "The page embeds your own query in the browser with the same model, the same 256-piece limit and the same pooling as the stored vectors. Typed questions are compared with the paragraphs exactly as the 500 test questions were.",
      ],
      mistake: "Embedding whole documents with a model that reads 256 word pieces and assuming the vector covers them. Check each document's length in word pieces against the model's limit before indexing.",
      lab: { view: "dense-search", label: "Dense against BM25", task: "Type a question whose answer is near the end of a long paragraph. Does dense search find it?" },
    },
  ],
  guided: "Before opening **Dense against BM25**, predict which ranker finds the gold paragraph for *What modern city is located on the original Huguenot colony?* and why. Check it, then find a question in **Who wins where** that dense search loses badly, and explain what its vector misses.",
  build: {
    id: "m09-dense",
    title: "Search by cosine and compare with BM25",
    packages: ["numpy"],
    data: "m09",
    parts: [
      part("dense", "p1", "Decode the stored vectors to unit length and return the k paragraphs with the highest cosine.", ["`np.linalg.norm(codes, axis=1, keepdims=True)` gives each row's length.", "`DOCS @ qv` gives all 343 cosines; `np.argsort(-cos, kind=\"stable\")[:k]` gives the best first."]),
      part("dense", "p2", "Rank every question's gold paragraph, then compare with BM25 question by question (with McNemar's exact test).", ["`S = QUESTIONS @ DOCS.T` is 500 × 343; the rank is `1 + (S[i] > S[i, g]).sum()`.", "A question counts for one ranker alone when that ranker has rank 1 and the other doesn't."]),
      part("dense", "p3", "Take each question's top cosine and test whether a cut-off separates answerable from unanswerable questions.", ["`(Q @ DOCS.T).max(axis=1)` gives each row's best cosine.", "AUC: over every (answerable, unanswerable) pair, count wins as 1 and ties as 0.5, then divide by the number of pairs."]),
    ],
  },
  local: [localListing("dense-squad", "Dense retrieval with sentence-transformers on all of SQuAD 2.0 dev", ["sentence-transformers", "torch"])],
  checks: [
    { id: "m09-dn-cos", prompt: "Why can dense retrieval score every paragraph with one matrix-vector product?", options: ["Because the model reads each question and paragraph together", "Because the vectors have unit length, so cosine is just the dot product, and paragraph vectors are computed ahead of time", "Because BM25 has already filtered the paragraphs", "Because MiniLM outputs one number per paragraph"], correctIndex: 1, explanation: "A bi-encoder embeds question and paragraphs separately. With unit vectors, DOCS @ q gives all cosines at once. A model reading pairs together (a cross-encoder) must run once per pair." },
    { id: "m09-dn-squad", prompt: "On SQuAD, BM25 beats MiniLM (MRR 0.874 vs 0.804). What's the best conclusion?", options: ["Dense retrieval doesn't work", "SQuAD's questions share most of their words with the paragraph, which favours lexical matching; dense search wins where the words differ", "MiniLM needs a higher temperature", "The test is too small to say anything"], correctIndex: 1, explanation: "The difference is significant (McNemar p = 3.5e-06), but it comes from how SQuAD was written. On questions sharing under a third of their words, dense search scores 0.564 against 0.238. DPR's authors report the same pattern." },
    { id: "m09-dn-noans", prompt: "A dense search's top result has cosine 0.55. What does that tell you about whether it answers the question?", options: ["It's relevant: anything over 0.5 is", "Not much: unanswerable questions get similar top scores, because cosine measures topic, not answers", "It's irrelevant: scores under 0.6 are noise", "The answer is 55% likely to be correct"], correctIndex: 1, explanation: "The median top cosine is 0.603 for answerable and 0.515 for unanswerable questions, and the groups overlap heavily (AUC 0.665). Whether a passage answers is decided later, by a reranker or the answering model." },
  ],
  oneSentence: "Dense retrieval embeds questions and paragraphs separately and ranks by cosine: it finds paraphrases that BM25 can't, loses on exact words, names and numbers, always returns something, and reads only the first 256 word pieces; on SQuAD BM25 still wins overall, but they fail on different questions.",
  deeper: [
    { label: "Reimers & Gurevych 2019, Sentence-BERT", url: "https://arxiv.org/abs/1908.10084", adds: "How a bi-encoder is trained for sentence vectors, and why it's thousands of times faster than reading pairs." },
    { label: "Karpukhin et al. 2020, Dense Passage Retrieval for Open-Domain Question Answering", url: "https://arxiv.org/abs/2004.04906", adds: "Training a dense retriever for QA; it beats BM25 on four datasets and loses on SQuAD, with the reasons." },
    { label: "Thakur et al. 2021, BEIR: a heterogeneous benchmark for zero-shot IR", url: "https://arxiv.org/abs/2104.08663", adds: "18 datasets outside the models' training data: BM25 is a robust baseline that many dense retrievers fall below." },
  ],
};
