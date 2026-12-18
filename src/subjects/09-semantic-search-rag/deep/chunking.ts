import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const chunking: DeepLesson = {
  why: [
    "Lessons 1 to 3 searched SQuAD's paragraphs: someone had already cut each article into neat pieces of about 120 words. Real documents don't come like that. A policy, a contract or a manual is one long text, and the retriever has to return pieces small enough to fit in a prompt, with the answer inside.",
    "So you **chunk**: cut each document into pieces, embed or index every piece, and retrieve pieces. Every RAG pipeline makes this choice, often without measuring it. How big should a chunk be? Should neighbouring chunks overlap? Should cuts follow sentences or paragraphs? Should each chunk carry its document's title? The usual answers are rules of thumb copied from tutorials.",
    "This lesson measures them. The 10 articles become long documents again (2,322 to 6,172 words each) and different chunkers cut them up. A chunk counts as a hit only if it holds the whole answer at its position. We compare settings in two ways: hit@5, the usual measure, and whether the answer arrives within a fixed **word budget**, which is what a prompt can actually hold. The two measures pick different winners.",
  ],
  worked: [
    { kind: "text", text: "Start with no chunking: one vector per article, and one BM25 document per article. Finding the right article is easy, since there are only 10:" },
    {
      kind: "table",
      caption: "One vector per article",
      columns: ["measure", "BM25", "dense (MiniLM)"],
      rows: [
        ["right article ranked 1st (10 to choose from)", 0.946, 0.78],
        ["answer within 1,024 words passed on", 0, 0],
      ],
      source: "worked/chunking.py",
    },
    { kind: "text", text: "Retrieval found the article, but the smallest article is 2,322 words, so it can't be passed on within 1,024 words. MiniLM also reads only the first 256 word pieces (about 194 words here), so each article's vector describes its opening. Now cut the articles in different ways:" },
    {
      kind: "table",
      caption: "What each chunker produces",
      columns: ["setting", "chunks", "mean words", "answers cut in two", "longer than MiniLM reads"],
      rows: [
        ["32 words, 0% overlap", 1275, 31.9, 23, 0],
        ["32 words, 50% overlap", 2537, 32, 0, 0],
        ["64 words, 0% overlap", 640, 63.6, 10, 0],
        ["64 words, 25% overlap", 849, 63.7, 0, 0],
        ["128 words, 0% overlap", 324, 125.6, 5, 1],
        ["256 words, 0% overlap", 165, 246.6, 2, 156],
        ["sentences, up to 64 words", 809, 50.3, 0, 0],
        ["sentences, up to 128 words", 368, 110.5, 0, 1],
        ["SQuAD's paragraphs", 343, 118.6, 0, 23],
        ["whole articles", 10, 4068.1, 0, 10],
      ],
      source: "worked/chunking.py",
    },
    { kind: "text", text: "Without overlap, some answers straddle a boundary and no chunk holds them whole: 23 at 32 words, 10 at 64. Any overlap, or cutting at sentence ends, brings that to 0, at the cost of more chunks to embed and store. Chunks of 256 words are mostly longer than MiniLM reads, so their vectors ignore the end. Now retrieval, measured two ways:" },
    {
      kind: "table",
      caption: "Hit@5 against hits within a 512-word budget",
      columns: ["setting", "hit@5 BM25", "hit@5 dense", "within 512 words BM25", "within 512 words dense"],
      rows: [
        ["32 words, 0% overlap", 0.752, 0.698, 0.82, 0.826],
        ["32 words, 50% overlap", 0.864, 0.824, 0.934, 0.92],
        ["64 words, 0% overlap", 0.856, 0.814, 0.89, 0.856],
        ["64 words, 25% overlap", 0.914, 0.876, 0.93, 0.914],
        ["128 words, 0% overlap", 0.91, 0.844, 0.902, 0.824],
        ["128 words, 25% overlap", 0.926, 0.88, 0.912, 0.854],
        ["256 words, 0% overlap", 0.942, 0.824, 0.872, 0.682],
        ["256 words, 25% overlap", 0.946, 0.88, 0.88, 0.752],
        ["sentences, up to 64 words", 0.91, 0.862, 0.932, 0.904],
        ["sentences, up to 128 words", 0.934, 0.838, 0.924, 0.804],
        ["SQuAD's paragraphs", 0.94, 0.918, 0.918, 0.89],
      ],
      source: "worked/chunking.py",
    },
    { kind: "text", text: "By hit@5, bigger chunks look better: five 256-word chunks are 1,280 words, five 32-word chunks only 160. At a fixed budget of 512 words the order flips, and small overlapping chunks lead. Dense search suffers most from big chunks, because MiniLM reads only their first 194 words or so. Which differences are real? Compare settings question by question:" },
    {
      kind: "table",
      caption: "Paired at a 512-word budget (dense): answer found by one setting only",
      columns: ["comparison", "only the first", "only the second", "exact McNemar p"],
      rows: [
        ["64 words, 25% overlap against 64 words, 0% overlap", 43, 14, "0.00015"],
        ["64 words, 25% overlap against SQuAD's paragraphs", 33, 21, "0.13"],
        ["64 words, 25% overlap against 256 words, 0% overlap", 126, 10, "1.1e-26"],
      ],
      source: "worked/chunking.py",
    },
    { kind: "text", text: "Overlap is a real gain, and so is avoiding chunks the model can't read. Against SQuAD's hand-made paragraphs, though, 64-word overlapping chunks aren't significantly better (p = 0.13): sensible natural units are hard to beat. Last, a common trick: put the article's title in front of every chunk, as the DPR paper did." },
    {
      kind: "table",
      caption: "The article title in front of each chunk (dense)",
      columns: ["setting", "MRR", "within 512 words"],
      rows: [
        ["64 words, 0% overlap", 0.66, 0.856],
        ["64 words, 0% overlap, title in front", 0.672, 0.858],
        ["128 words, 0% overlap", 0.706, 0.824],
        ["128 words, 0% overlap, title in front", 0.695, 0.814],
        ["SQuAD's paragraphs", 0.804, 0.89],
        ["SQuAD's paragraphs, title in front", 0.793, 0.888],
      ],
      source: "worked/chunking.py",
    },
    { kind: "text", text: "No consistent effect here. Our 10 articles are on very different topics, and SQuAD's questions name their subject, so the title adds little. It helps more when many documents share a vocabulary (ten product manuals, a hundred contracts) and a chunk alone doesn't say which one it comes from." },
  ],
  concept: [
    {
      heading: "Why chunk: whole documents don't fit",
      paragraphs: [
        "Two limits force chunking. The embedding model reads a fixed number of tokens: all-MiniLM-L6-v2 truncates at 256 word pieces, about 194 words of this text, and many larger models stop at 512. A vector for a 4,000-word article describes only its opening. And the generator has a context window and a cost per token, so you can pass on only so much text. Even when the right document is found, the answer has to arrive in a piece small enough to use.",
        "Our whole-article run shows both. BM25 puts the right article first for 94.6% of questions and dense search for 78.0%, but not one answer arrives within 1,024 words, because the smallest article is 2,322 words long. A retriever that \"finds the document\" can still be useless for RAG.",
        "Chunking also decides what a hit means. Lessons 1 to 3 judged by the gold paragraph. Once you cut your own chunks, there's no gold chunk any more. Here a chunk is a hit when it holds a whole answer at its recorded position. That works for any chunker without new judgments. Matching the answer's text instead would be wrong: 41% of answers' text also appears somewhere else in the articles.",
      ],
      mistake: "Embedding whole documents with a model that reads 256 word pieces and trusting the scores. The vector covers the first page; everything after it is invisible to search.",
      lab: { view: "chunk-shape", label: "What each chunker produces", task: "Compare the chunk counts and the last column. Which settings does MiniLM read in full, and how many vectors does each need?" },
    },
    {
      heading: "Fixed windows, boundaries and overlap",
      paragraphs: [
        "The simplest chunker cuts every N words. It's fast and predictable, but it ignores the text: a boundary can land mid-sentence or mid-answer. At 64 words with no overlap, 10 of the 500 answers are split between two chunks, and no chunk holds them whole. *What happens to the norm when a number is multiplied by p?* is one: its answer, *gets smaller*, starts at the end of one chunk and finishes in the next.",
        "**Overlap** starts each window before the previous one ends. With 25% overlap, a 64-word window starts every 48 words, so anything shorter than 16 words that crosses one boundary lies whole in the next chunk. Cut answers drop to 0. The gain is larger than the 10 rescued answers: within 512 words, dense search finds 43 answers that the non-overlapping chunks miss and loses 14 (exact McNemar p = 0.00015). Overlap also keeps a little context on both sides of a sentence.",
        "Overlap isn't free. 25% overlap means a third more chunks to embed and store (849 against 640), and 50% means twice as many. Retrieved chunks repeat each other, so part of the budget is spent on text you've already passed on. More overlap didn't help here: 50% is no better than 25% at 64 words.",
      ],
      formula: {
        expr: "step = round(size · (1 − overlap));  chunks ≈ words / step",
        symbols: [
          { sym: "size", meaning: "words per chunk" },
          { sym: "overlap", meaning: "share of each chunk repeated from the one before" },
        ],
        example: "64 words, 25% overlap: step 48; Warsaw's 6,172 words make about 129 chunks.",
      },
      mistake: "Adding overlap to fix cut answers and then counting retrieved chunks as if they were all new text. Two overlapping chunks in the top 5 share a quarter of their words.",
      lab: { view: "chunk-view", label: "Chunk boundaries", task: "On the norm question, set 64 words and no overlap: where does the boundary fall? Raise the overlap until a chunk holds the whole answer. What's the smallest overlap that works?" },
    },
    {
      heading: "How big? Count by budget, not by chunks",
      paragraphs: [
        "Small chunks are precise: a 32-word chunk holding the answer is mostly answer, and its vector is about one thing. Big chunks carry more context and give more chances to contain the answer. Which matters more depends on what you hold fixed.",
        "**hit@k fixes the number of chunks.** By hit@5 the biggest chunks look best: 256-word chunks with BM25 reach 0.942, and whole articles would reach 0.996. But five 256-word chunks are 1,280 words and five articles about 20,000. **A word budget fixes the text.** Within 512 words, which is what you might put in a prompt, the order flips: small overlapping chunks lead (dense 0.920 at 32 words with 50% overlap, 0.914 at 64 words with 25%), and 256-word chunks fall to 0.682.",
        "Dense search pays twice for big chunks. A chunk's vector averages more topics, so it matches the question less sharply, and past about 194 words MiniLM doesn't read it at all. Compare at 512 words: BM25 gets 0.872 from 256-word chunks, dense only 0.682. Pick a chunk size that your embedding model reads whole, then compare settings at the budget your prompt really has.",
      ],
      mistake: "Comparing chunk sizes by hit@k. It rewards bigger chunks for returning more text. Compare at a fixed number of words (or tokens) passed on instead.",
      lab: { view: "chunk-budget", label: "Which chunking wins", task: "Switch the measure from hit@5 to 512 words, then to 1,024. Which setting leads each time? Then switch to BM25: does it suffer from big chunks as much as dense search?" },
    },
    {
      heading: "Following the text's structure",
      paragraphs: [
        "Instead of counting words you can cut where the text does. A **sentence chunker** packs whole sentences until the next one would pass the size limit. Its chunks vary in length, but it never splits a sentence, so no answer is cut, without paying for overlap. Up to 64 words, it makes 809 chunks and finds the answer within 512 words for 90.4% of questions with dense search. That's close to 64-word windows with 25% overlap (91.4%), which make 849.",
        "Sentence splitting is harder than it looks. Our splitter cuts after a full stop followed by a space, so *St.*, *U.S.* and *e.g.* all end a sentence for it: they appear 28 times in these articles. Libraries use rules or models for abbreviations, decimals and quotes. Markdown headings, list items and table rows are better boundaries still, when a document has them.",
        "SQuAD's **paragraphs** are the natural units an author chose, and they do well: dense hit@5 0.918, the best of all settings, and 0.890 within 512 words. 64-word overlapping chunks beat them on 33 questions and lose on 21 (p = 0.13), not a significant difference. Paragraphs carry one more risk: 23 of them are longer than MiniLM reads. A practical recipe is to split on structure first and fall back to sentences, then words, for pieces still too long.",
      ],
      mistake: "Trusting a chunker's defaults without looking at its chunks. Print a few around known answers: a splitter that breaks on every abbreviation, or one that glues a heading to the wrong section, shows up immediately.",
      lab: { view: "chunk-view", label: "Chunk boundaries", task: "Switch to whole sentences, 64 words. Do the chunks near the answer start and end at sentence ends? How many chunks does the setting make, and how many answers does it cut?" },
    },
    {
      heading: "Context for a chunk: the title trick, and what to measure",
      paragraphs: [
        "A chunk cut from the middle of a document can lose its subject: *It moved there two years later* doesn't say what *it* is, or where *there* is. A common fix is to put the document's title, or a section heading, in front of each chunk before embedding it. The DPR paper prepended each passage's article title. Some pipelines go further and have an LLM write a sentence of context for every chunk.",
        "Measure it before relying on it. Here the title made no consistent difference: dense MRR moved from 0.660 to 0.672 for 64-word chunks, and from 0.706 to 0.695 for 128-word ones. Our articles are on very different topics, and SQuAD's questions usually name their subject. The trick matters when documents share a vocabulary and a chunk alone can't tell you which document it belongs to.",
        "Chunking choices interact with everything downstream: the retriever, the budget, the generator. Measure them like any other setting: judge hits by answer position, compare at a fixed budget, and compare settings question by question. On all of SQuAD dev (35 articles, 5,928 questions), the \"Run it locally\" listing shows the same pattern: within 512 words, 64-word chunks with 25% overlap score 0.883 against 0.840 without overlap and 0.632 for 256-word chunks.",
      ],
      mistake: "Adopting a trick (titles, LLM-written context, semantic chunking) because a blog post reported gains on different data. Effects this size depend on the documents and the questions; ours was zero.",
      lab: { view: "chunk-budget", label: "Which chunking wins", task: "Tick the title-in-front variants. Where do they land, compared with the same setting without a title?" },
    },
  ],
  guided: "Before opening **Chunk boundaries**, predict whether 64-word chunks without overlap hold the answer to *What happens to the norm when a number is multiplied by p?*. Check it, find the smallest overlap that fixes it, then open **Which chunking wins** and explain why the winner changes between hit@5 and a 512-word budget.",
  build: {
    id: "m09-chunking",
    title: "Chunk long documents and judge chunks by answer position",
    packages: [],
    data: "m09",
    parts: [
      part("chunking", "p1", "Cut each article into fixed word windows with overlap, and count the answers no chunk holds whole.", ["Each window starts `step` words after the last: `for s0 in range(0, len(words), step)`; stop once `s0 + size >= len(words)`.", "A hit needs the same article and `start <= answer_start` and `answer_end <= end`."]),
      part("chunking", "p2", "Pack whole sentences into chunks up to a word limit.", ["Close the current chunk first when `n + k > size` (and there is a current chunk).", "Then extend: `cur = (cur[0], e) if cur else (s, e)` and `n += k`."]),
      part("chunking", "p3", "Fill a word budget in rank order, then compare settings by hit@5 and by hits within 512 words.", ["Stop at the first chunk that doesn't fit: `if used + lengths[c] > budget: break`.", "Each result row is `[first-hit rank, within 128, 256, 512, 1024]`; a first-hit rank of 0 means no hit in the top 50."]),
    ],
  },
  local: [localListing("chunk-squad", "Chunking with sentence-transformers on all of SQuAD 2.0 dev", ["sentence-transformers", "torch"])],
  checks: [
    { id: "m09-ch-overlap", prompt: "With 64-word chunks and no overlap, 10 answers have no chunk that holds them whole. What does 25% overlap do?", options: ["Nothing: the answers are still cut", "Every boundary region appears whole in some chunk, so no answer here is cut; it costs a third more chunks", "It halves the number of chunks", "It only helps BM25"], correctIndex: 1, explanation: "Each window starts 48 words after the last, so short spans across a boundary lie whole in the next chunk. 849 chunks instead of 640, and dense search finds 43 answers within 512 words that it missed before (14 the other way, p = 0.00015)." },
    { id: "m09-ch-budget", prompt: "By hit@5, 256-word chunks beat 64-word chunks. Why might you still choose 64?", options: ["64 is a power of two", "Five 256-word chunks are 1,280 words; at a fixed 512-word budget, smaller chunks deliver the answer more often, and MiniLM reads 64-word chunks whole", "hit@5 is always wrong", "Big chunks have higher idf"], correctIndex: 1, explanation: "hit@k fixes the number of chunks, not the text. Within 512 words, dense search scores 0.914 with 64-word overlapping chunks and 0.682 with 256-word ones, which MiniLM mostly truncates." },
    { id: "m09-ch-title", prompt: "Putting the article title in front of each chunk made no consistent difference here. When would you expect it to help?", options: ["Never: titles are noise", "When many documents share a vocabulary and a chunk alone doesn't say which document it's from", "Only for BM25", "Only for chunks over 256 words"], correctIndex: 1, explanation: "Our 10 articles are on distinct topics and the questions name their subject. Ten similar product manuals are the opposite case: the title is the only thing that tells their chunks apart." },
  ],
  oneSentence: "Chunk long documents into pieces your embedding model reads whole, overlap or cut at sentences so answers aren't split, and compare settings at the word budget your prompt really has, not by hit@k, which rewards big chunks for returning more text.",
  deeper: [
    { label: "Karpukhin et al. 2020, Dense Passage Retrieval (§4.1, the passage collection)", url: "https://arxiv.org/abs/2004.04906", adds: "Wikipedia cut into disjoint 100-word passages with the article title prepended: the setup most RAG work copied." },
    { label: "Lewis et al. 2020, Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", url: "https://arxiv.org/abs/2005.11401", adds: "The original RAG model, retrieving those 100-word chunks for a generator." },
  ],
};
