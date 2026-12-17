import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const bm25: DeepLesson = {
  why: [
    "Lesson 1's word-overlap ranker had two obvious flaws. Every shared word counted the same, so *world* (in 44 paragraphs) mattered as much as *Hobson* (in 3). And a paragraph scored the same whether it mentioned a word once or five times, in 40 words or in 200. Its scores were small whole numbers, so the gold paragraph tied with others in 175 of 500 questions.",
    "**BM25** fixes all three with ideas from the 1970s to the 1990s, and it's still the first thing to try. Elasticsearch, OpenSearch and Solr rank with it by default, and most RAG systems that use \"hybrid search\" (lesson 6) combine it with vectors. It needs no training and no GPU, and you can explain any score it gives by pointing at the words.",
    "This lesson builds BM25 one idea at a time on our 343 paragraphs and measures each step on the 500 questions: weight rare words up (idf), let repeated words count but with diminishing returns (k1), and stop long paragraphs winning just by being long (b). It ends where BM25 stops: words that mean the same but are spelled differently, which is what dense retrieval (lesson 3) is for.",
  ],
  worked: [
    { kind: "text", text: "Lesson 1's ranker put the gold paragraph 3rd for *How did Hobson argue to rid the world of imperialism?*: the gold (Imperialism ¶21) and another paragraph (Imperialism ¶33) both share 3 words with the question, and the tie went the other way. Here is what BM25 (k1 = 1.2, b = 0.75) does with the same words:" },
    {
      kind: "table",
      caption: "BM25 weights for one question: the gold paragraph and word overlap's top pick",
      columns: ["term", "paragraphs with it", "idf", "tf in ¶21 (gold)", "BM25 in ¶21", "tf in ¶33", "BM25 in ¶33"],
      rows: [
        ["argue", 4, 4.34, 0, 0, 1, 2.68],
        ["hobson", 3, 4.59, 3, 6.87, 0, 0],
        ["imperialism", 23, 2.68, 3, 4.02, 4, 3.6],
        ["rid", 0, 6.53, 0, 0, 0, 0],
        ["world", 44, 2.05, 2, 2.64, 1, 1.27],
        ["total (length 99 vs 202 words; average 80.6)", "", "", "", 13.54, "", 7.55],
      ],
      source: "worked/bm25.py",
    },
    { kind: "text", text: "All three ideas show. *Hobson* is rare, so it's worth more than *world*. Three mentions of Hobson are worth 6.87, not three times one mention's weight. And ¶33 is 202 words long, so its 4 mentions of *imperialism* score less than ¶21's 3. *Rid* appears in no paragraph: the highest idf of all, and it adds nothing. Now the same steps on all 500 questions:" },
    {
      kind: "table",
      caption: "From word overlap to BM25, one idea at a time (500 questions)",
      columns: ["ranker", "hit@1", "recall@10", "MRR"],
      rows: [
        ["word overlap (lesson 1)", 0.708, 0.942, 0.791],
        ["+ idf: rare words count more (k1 = 0)", 0.768, 0.966, 0.841],
        ["+ term frequency, saturating (k1 = 1.2, b = 0)", 0.778, 0.968, 0.85],
        ["+ length normalisation (k1 = 1.2, b = 0.75): BM25", 0.822, 0.968, 0.874],
        ["BM25 + a crude plural fix (strip a final s)", 0.812, 0.968, 0.872],
      ],
      source: "worked/bm25.py",
    },
    { kind: "text", text: "idf does most of the work. The gold paragraph now ties with another in only 4 questions. The plural fix was a guess worth testing, and it didn't help: it joins *Normans* to *Norman* but also merges words it shouldn't. Is BM25 really better, or lucky on these 500? Compare it with word overlap question by question:" },
    {
      kind: "table",
      caption: "BM25 against word overlap, question by question",
      columns: ["outcome", "questions"],
      rows: [
        ["gold ranked higher by BM25", 118],
        ["gold ranked higher by word overlap", 27],
        ["same rank", 355],
        ["right at rank 1 only with BM25", 69],
        ["right at rank 1 only with word overlap", 12],
        ["exact McNemar p for hit@1", "7.0e-11"],
      ],
      source: "worked/bm25.py",
    },
    { kind: "math", text: "McNemar uses only the 81 questions where the two disagree at rank 1. If neither ranker were better, each would win about half: 12 or fewer of 81 has probability 7.0e-11 (two-sided)." },
    { kind: "text", text: "Finally the two settings, k1 and b. Choose them on half A of the questions and report on half B, which the choice never saw:" },
    {
      kind: "table",
      caption: "Tune on half A, report on half B (MRR, 250 questions each)",
      columns: ["setting", "half A (tuned on)", "half B (held out)"],
      rows: [
        ["defaults k1 = 1.2, b = 0.75", 0.884, 0.864],
        ["best on half A: k1 = 1.5, b = 0.75", 0.885, 0.865],
        ["worst on half A: k1 = 5, b = 0", 0.828, 0.817],
      ],
      source: "worked/bm25.py",
    },
    { kind: "text", text: "Tuning bought 0.001 on held-out questions. The two halves differ by 0.02 at every setting, twenty times more than tuning gained. Sensible defaults are fine here; awful settings (k1 = 5, b = 0) do cost something." },
  ],
  concept: [
    {
      heading: "The inverted index: only look where the words are",
      paragraphs: [
        "Scoring every document for every query doesn't scale. An **inverted index** turns the collection around: for each term, a **postings list** of the documents that contain it and how often (the term frequency, tf). Our 343 paragraphs have 7,285 distinct terms after stop words. To score a question you walk only the postings of its own words. A paragraph that shares no word with the question is never touched and scores 0.",
        "Two numbers fall out of the index for free: a term's **document frequency** (df), the length of its postings list, and each document's length. BM25 needs nothing else. That's why lexical search engines can hold billions of documents: the index is built once, and a query reads a few postings lists.",
        "Tokenisation decides what counts as the same term. We lower-case, split on anything that isn't a letter or digit, and drop a short stop list, so *Hobson's* becomes *hobson* and *s*. Real engines also stem (*argued* → *argu*) or lemmatise. Whatever you choose must be applied identically to documents and queries, and its effect measured, not assumed: our crude plural fix made results slightly worse.",
      ],
      mistake: "Tokenising queries differently from documents, for example lower-casing one but not the other. The query term then has an empty postings list and silently scores nothing.",
      lab: { view: "bm25-terms", label: "One question's terms", task: "Pick the Spanish and Portuguese question. Which term has no postings at all, and why? Then type a query of your own and look at the df of each word." },
    },
    {
      heading: "idf: rare words carry the meaning",
      paragraphs: [
        "A word in every paragraph says nothing about which paragraph answers the question; a word in three says a lot. **Inverse document frequency** turns df into a weight: high for rare terms, low for common ones. BM25's idf comes from the probabilistic model of Robertson and Spärck Jones (1976): log((N − df + 0.5) / (df + 0.5)).",
        "That original form goes **negative** when a term is in more than half the documents, so matching a very common word would lower a score. Lucene, and so Elasticsearch, adds 1 inside the logarithm, which keeps every idf positive. It makes almost no difference here (bm25s gives MRR 0.863 with Lucene's idf and 0.864 with Robertson's on the full SQuAD dev set), but it matters for collections full of repeated boilerplate.",
        "Weighting by idf alone, with k1 = 0 so repeats don't count, already lifts MRR from 0.791 to 0.841. It's also what breaks most of word overlap's ties: two paragraphs that share three words rarely share three words of the same rarity.",
      ],
      formula: {
        expr: "idf(t) = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))",
        symbols: [
          { sym: "N", meaning: "documents in the collection (343)" },
          { sym: "df(t)", meaning: "documents that contain term t: the length of its postings list" },
        ],
        example: "hobson (df 3): ln(1 + 340.5 / 3.5) = 4.59; world (df 44): ln(1 + 299.5 / 44.5) = 2.05.",
      },
      lab: { view: "bm25-curves", label: "Saturation and idf", task: "Compare the two idf curves. At what document frequency does the original form go negative, and what would that do to a paragraph that matches the word?" },
    },
    {
      heading: "Term frequency that saturates: k1",
      paragraphs: [
        "A paragraph that mentions *Hobson* three times is probably more about Hobson than one that mentions him once, but not three times more. BM25 lets tf count with diminishing returns: tf · (k1 + 1) / (tf + k1). With k1 = 1.2, one occurrence is worth 1, two are worth 1.38, ten are worth 1.96, and no number of repeats gets past k1 + 1 = 2.2.",
        "**k1** sets how fast the curve flattens. At k1 = 0 every occurrence after the first is ignored (binary matching weighted by idf). As k1 grows, tf counts more and more linearly, and a paragraph can win by repeating one query word. The usual range is k1 = 1.2 to 2.0. On our questions k1 = 5 drops MRR to 0.843 (b = 0.75).",
        "The (k1 + 1) factor only makes one occurrence in an average-length document worth exactly 1. It multiplies every score by the same constant, so it never changes a ranking. Recent Lucene versions leave it out, and the library bm25s does too: its scores times 2.2 equal ours for every question.",
      ],
      formula: {
        expr: "BM25(q, d) = Σ_{t ∈ q} idf(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · (1 − b + b · |d| / avgdl))",
        symbols: [
          { sym: "tf(t, d)", meaning: "occurrences of term t in document d" },
          { sym: "k1", meaning: "saturation: 0 = binary, large = nearly linear (default 1.2)" },
          { sym: "b, |d|, avgdl", meaning: "length normalisation (default 0.75), d's length in terms, the average length (80.6)" },
        ],
        example: "hobson in ¶21: tf 3, length 99 → 4.59 · 3 · 2.2 / (3 + 1.2 · (0.25 + 0.75 · 99 / 80.6)) = 6.87.",
      },
      mistake: "Counting a repeated query word once per repetition and also using a large k1. A question that says *prime* twice then pulls hard towards paragraphs that repeat *prime*. Here each distinct query word counts once.",
      lab: { view: "bm25-curves", label: "Saturation and idf", task: "Set k1 to 0, then 1.2, then 5. How much is the tenth occurrence worth compared with the first in each case?" },
    },
    {
      heading: "Long documents: b",
      paragraphs: [
        "Long paragraphs mention more words more often simply because they're long. Without a correction they win too often. BM25 divides the term frequency by a length factor: 1 − b + b · |d| / avgdl. **b = 0** ignores length. **b = 1** scales fully, so a paragraph twice the average length needs twice the occurrences for the same weight. The usual default is 0.75.",
        "In the Hobson example, ¶33 has 202 words, two and a half times the average. Its four mentions of *imperialism* score 3.60, less than ¶21's three mentions at 99 words (4.02). On all 500 questions, adding length normalisation is the second-biggest single step: MRR 0.850 → 0.874 and hit@1 0.778 → 0.822.",
        "Length normalisation assumes a long document is long because it's verbose, not because it covers more topics. When documents really cover more (a whole manual against a single FAQ answer), you usually split them into chunks first. That's lesson 4, and it changes what \"average length\" means.",
      ],
      mistake: "Comparing b settings on a collection with very uniform lengths and concluding b doesn't matter. b only acts on differences in length; our paragraphs run from 18 to 385 words after stop words.",
      lab: { view: "bm25-terms", label: "One question's terms", task: "On the Hobson question, drag b from 0.75 to 0 and watch ¶33's weights. At what b does the gold paragraph lose first place, if it does?" },
    },
    {
      heading: "Measuring it: paired, held out, and where it fails",
      paragraphs: [
        "Two rankers scored on the same questions should be compared **question by question**. Of 500, BM25 ranks the gold paragraph higher in 118 and lower in 27. At rank 1 they disagree on 81 questions, 69 to 12 in BM25's favour, and McNemar's exact test gives p = 7.0e-11. That's a real difference, not luck in the sample.",
        "Settings tuned on the questions you report are optimistic. Tuned on half A, the best of 50 settings (k1 = 1.5, b = 0.75) scores 0.865 on half B, against 0.864 for the defaults. The difference between the halves, 0.02, is larger than anything tuning bought. With this little data, report defaults, or tune on a separate set.",
        "And read the failures. BM25 puts the gold paragraph outside the top 10 for 16 questions. In most, the question's words aren't the paragraph's words: *Norman* against *Normans* and *Northman*, a misspelt *independance*, *located* against a paragraph that never says it. A few questions, like *How was this possible?*, only make sense next to their paragraph. No ranker can fix those, and lexical matching can't fix the first kind. Lesson 3 tries meaning instead of spelling.",
      ],
      mistake: "Tuning k1 and b on the test questions and reporting the best score. It looks like progress, but here it's 0.001 of real gain inside 0.02 of noise.",
      lab: { view: "bm25-grid", label: "k1 × b grid", task: "Find the best cell on half A, then switch to half B. Does it stay best? How far apart are the two halves at the defaults?" },
    },
  ],
  guided: "Before opening **One question's terms**, predict the rank of the gold paragraph for the Norman question under BM25. Then check it, read the question's terms and their postings, and explain what no lexical ranker can do here.",
  build: {
    id: "m09-bm25",
    title: "Build BM25 from an inverted index",
    packages: [],
    data: "m09",
    parts: [
      part("bm25", "p1", "Build the inverted index (term → {document: tf}) and Lucene's idf.", ["`postings = index.setdefault(t, {})`, then add 1 to `postings[i]`.", "df is the number of documents in the term's postings: `len(INDEX.get(term, {}))`."]),
      part("bm25", "p2", "Score every paragraph with BM25, walking only the question's postings lists.", ["Loop over `sorted(set(tokens(question)))` so each word counts once.", "Length factor: `1 - b + b * len(DOCS[i]) / AVGDL`.", "Add `w * (tf * (k1 + 1) / (tf + k1 * norm))` to `scores[i]`: keep the brackets, so equal scores stay exactly equal."]),
      part("bm25", "p3", "Tune k1 and b on half A of the questions and report the choice on half B.", ["Pick with `max(settings, key=lambda kb: mrr(A, *kb))`: half A only.", "Then measure that one setting on both halves."]),
    ],
  },
  local: [localListing("bm25s-squad", "BM25 from the bm25s library on all of SQuAD 2.0 dev", ["bm25s"])],
  checks: [
    { id: "m09-bm-idf", prompt: "A query word appears in every one of 343 paragraphs. What does BM25 with Lucene's idf do with it?", options: ["Weights it highest because it always matches", "Gives it an idf near 0, so it barely changes any ranking", "Makes the score negative", "Removes the paragraph"], correctIndex: 1, explanation: "ln(1 + 0.5 / 343.5) ≈ 0.001. Robertson and Spärck Jones's original form would give it a negative weight; Lucene's adds 1 inside the log to prevent that." },
    { id: "m09-bm-k1", prompt: "With k1 = 0, what does a paragraph that mentions a query word five times score for that word, compared with one mention?", options: ["Five times as much", "The same: k1 = 0 ignores repeats", "Nothing", "Half as much"], correctIndex: 1, explanation: "tf · (0 + 1) / (tf + 0) = 1 for any tf above 0. k1 = 0 is idf-weighted binary matching, which already lifts MRR from 0.791 to 0.841 here." },
    { id: "m09-bm-tune", prompt: "You try 50 (k1, b) settings on your 500 test questions and report the best MRR. What's wrong?", options: ["Nothing, that's how tuning works", "The best of 50 on the same questions is optimistic: tune on one set and report on another", "MRR can't be used for BM25", "You should only try the defaults"], correctIndex: 1, explanation: "Tuned on half A here, the best setting gains 0.001 on held-out half B, while the halves differ by 0.02. Picking the maximum of many noisy scores overstates every one of them." },
  ],
  oneSentence: "BM25 scores a document by its query words, each weighted by rarity (idf), with repeats saturating (k1) and long documents normalised (b): here idf does most of the work, the defaults are as good as tuned settings, and what's left is words that mean the same but are spelled differently.",
  deeper: [
    { label: "Robertson & Zaragoza 2009, The Probabilistic Relevance Framework: BM25 and Beyond", url: "https://doi.org/10.1561/1500000019", adds: "Where each part of BM25 comes from, the variants, and how k1 and b behave." },
    { label: "Manning, Raghavan & Schütze, Introduction to Information Retrieval, §11.4.3 Okapi BM25", url: "https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html", adds: "A short derivation from the binary independence model, with the usual parameter ranges." },
  ],
};
