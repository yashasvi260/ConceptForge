import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const topicWords: DeepLesson = {
  why: [
    "HDBSCAN gave us 18 clusters of queries and five noise points, but a cluster is just a list of document numbers. Before an analyst can use it, it needs a description: a handful of words that say what the documents share. BERTopic builds that description with **c-TF-IDF**, TF-IDF computed on topics instead of documents. It is the reason the clustering step can stay unaware of words: any embedding model and any clustering can go in front of it.",
    "The words you get depend on choices that look minor. Leaving English stop words in, which is BERTopic's default, puts \"it\", \"my\" and \"how\" in the top five of many topics. Removing them with scikit-learn's list also removes \"top\" and \"up\", the most important words of two of our topics. On top of c-TF-IDF, BERTopic can rerank the words with embeddings (**KeyBERTInspired**) or spread them out (**maximal marginal relevance**, MMR). On our queries KeyBERTInspired names the intent in only 7 of 18 topics; on all 77 intents it does best.",
    "In this lesson you'll build c-TF-IDF and MMR from scratch, check both against BERTopic's own output, and compute the two scores people use to compare topic words, NPMI coherence and topic diversity. You'll also see why neither score settles which words to show.",
  ],
  worked: [
    { kind: "text", text: "First, what c-TF-IDF does with one topic. These are the eight highest-weighted words of topic 0 (stop words removed), with the parts of each weight and where the word would rank by plain count:" },
    {
      kind: "table",
      caption: "Inside c-TF-IDF: topic 0 (mostly card_arrival), its 8 highest-weighted words (A = 116)",
      columns: ["word", "count in topic", "count everywhere", "share in topic", "idf", "c-TF-IDF", "rank by count"],
      rows: [
        ["card", 42, 79, 0.255, 0.904, 0.23, 1],
        ["new", 14, 18, 0.085, 2.007, 0.1703, 2],
        ["arrive", 6, 6, 0.036, 3.012, 0.1095, 4],
        ["long", 7, 12, 0.042, 2.367, 0.1004, 3],
        ["received", 5, 6, 0.03, 3.012, 0.0913, 6],
        ["track", 5, 6, 0.03, 3.012, 0.0913, 7],
        ["week", 6, 11, 0.036, 2.446, 0.089, 5],
        ["hasn", 4, 6, 0.024, 3.012, 0.073, 10],
      ],
      source: "worked/topic-words.py",
    },
    { kind: "text", text: "Next, the same six topics described four ways by BERTopic. The clustering is identical in every column; only the words change:" },
    {
      kind: "table",
      caption: "Four representations of the same topics (top 5 words each)",
      columns: ["topic (majority intent)", "c-TF-IDF, stop words kept", "c-TF-IDF, stop words removed", "KeyBERTInspired", "MMR, diversity 0.3"],
      rows: [
        ["card_arrival (67%)", "card, new, it, yet, arrive", "card, new, arrive, long, received", "bank, did, ok, help, mail", "card, arrive, received, hasn, mail"],
        ["exchange_rate (97%)", "exchange, rates, rate, your, how", "exchange, rates, rate, determined, foreign", "problem, rate, solution, transfer, pulled", "rates, foreign, basis, current, weekends"],
        ["wrong_rate (100%)", "rate, exchange, incorrect, bought, the", "rate, exchange, incorrect, bought, purchase", "charged, payment, charge, account, card", "rate, exchange, payment, purchased, currency"],
        ["top_up_limits (100%)", "top, up, ups, limit, limits", "ups, limits, limit, maximum, allowed", "max, maximum, highest, topping, card", "ups, limits, maximum, unlimited, day"],
        ["lost_phone (96%)", "phone, stolen, lost, do, app", "phone, stolen, lost, app, access", "stolen, stole, app, account, accessing", "phone, stolen, app, hotel, accessing"],
        ["top_up_failed (100%)", "up, top, work, why, not", "work, working, didn, declined, topup", "card, transaction, transfer, immediately, failed", "work, declined, topup, worked, card"],
      ],
      source: "worked/topic-words.py",
    },
    { kind: "text", text: "Finally, the scores. NPMI and diversity are computed over every topic's top five words; the last column counts topics whose top five contain a word from the intent's name:" },
    {
      kind: "table",
      caption: "Topic quality by representation (top 5 words per topic)",
      columns: ["representation", "NPMI", "diversity", "intent word in top 5"],
      rows: [
        ["c-TF-IDF, no stop words", 0.2615, 0.8667, "17 of 18"],
        ["c-TF-IDF, English stop words removed", 0.1089, 0.9222, "16 of 18"],
        ["KeyBERTInspired", -0.4853, 0.6778, "7 of 18"],
        ["MMR, diversity 0.3", -0.1777, 0.9444, "15 of 18"],
      ],
      source: "worked/topic-words.py",
    },
  ],
  concept: [
    {
      heading: "c-TF-IDF: TF-IDF with topics as the documents",
      paragraphs: [
        "Join all documents of a topic into one long document, count its words, and you have one row of a topic × word count table. BERTopic turns each row into shares (the counts divided by the topic's total number of words) and multiplies them by an idf that rewards words concentrated in few topics: log(1 + A / f), where f is the word's count over all topics and A is the average number of words per topic. Grootendorst (2022) gives the formula; BERTopic's ClassTfidfTransformer computes it, and our numpy version matches its weights exactly.",
        "In topic 0, \"card\" occurs 42 times, but 79 times overall, so its idf is only 0.904. It still comes first because a quarter of the topic's words are \"card\". \"arrive\" occurs only 6 times, all of them in topic 0; its idf of 3.012 lifts it above \"long\", which occurs 7 times. That's the trade c-TF-IDF makes: frequent within the topic, rare elsewhere.",
        "Two details are easy to miss. The noise documents (topic −1) form a class of their own, so they count in f and in A. And the words come from scikit-learn's CountVectorizer, whose tokens are runs of two or more letters or digits: \"hasn't\" becomes \"hasn\", and \"top-up\" becomes \"top\" and \"up\".",
      ],
      formula: {
        expr: "W(t, c) = (n(t, c) / Σ_t′ n(t′, c)) × log(1 + A / f(t))",
        symbols: [
          { sym: "n(t, c)", meaning: "how often word t occurs in the documents of topic c" },
          { sym: "f(t)", meaning: "how often t occurs in all topics, noise included" },
          { sym: "A", meaning: "the average number of words per topic, rounded down (116 here)" },
        ],
        example: "\"arrive\": 6 of topic 0's 165 words gives a share of 0.036; f = 6, so idf = log(1 + 116/6) = 3.012 and W = 0.036 × 3.012 = 0.1095.",
      },
      mistake: "Computing ordinary TF-IDF per document and averaging it over a topic's documents. That rewards words that are rare in every document, including typos and one-off names, instead of words that set one topic apart from the others.",
      lab: { view: "words-ctfidf", label: "c-TF-IDF for one topic", task: "Pick topic 0 and find a word whose rank by weight differs from its rank by count. Which column explains the difference?" },
    },
    {
      heading: "Stop words, in both directions",
      paragraphs: [
        "BERTopic's default CountVectorizer keeps every word. With 30 queries per topic, function words keep their place: 28 of the 90 top-five slots go to words on scikit-learn's English stop-word list, such as \"it\", \"my\", \"how\" and \"the\". Passing `CountVectorizer(stop_words=\"english\")` removes them; BERTopic's FAQ recommends doing it there, after clustering, rather than cleaning the documents before embedding.",
        "That list has 318 words, and some of them are domain words here. \"top\", \"up\", \"get\", \"can\" and \"same\" are all on it. For top_up_limits and top_up_failed, the stop-word version is left with \"ups\" and \"topup\", the leftovers of other spellings. The list was built for general English, not for a bank's support queries.",
        "Stop words change only the words, never the clusters: c-TF-IDF runs after clustering, and the document embeddings never saw the vectorizer. BERTopic's `update_topics` re-describes a fitted model's topics with a new vectorizer or representation without clustering again.",
      ],
      mistake: "Using a stop-word list without reading it. Check your top words for missing domain terms (here \"top\" and \"up\") and build your own list. A bigram doesn't rescue them: scikit-learn drops stop words before it forms n-grams, so \"top up\" never appears. Another option is `ClassTfidfTransformer(reduce_frequent_words=True)`, which damps very frequent words without a list.",
      lab: { view: "words-ctfidf", label: "c-TF-IDF for one topic", task: "Pick topic 13 or 15 and switch stop words between kept and removed. Which words disappear, and which of them did the topic need?" },
    },
    {
      heading: "Reranking with embeddings: KeyBERTInspired and MMR",
      paragraphs: [
        "**KeyBERTInspired** embeds each candidate word on its own and keeps the words closest to the topic, where the topic's vector is the mean embedding of five representative documents. The candidates are the topic's top 100 c-TF-IDF words. Our topics have only 21 to 71 distinct words each, so every word that occurs in a topic is a candidate, and nothing keeps generic words out. On our queries \"account\" is in the top five of 10 topics, and diversity falls to 0.678. For exchange_rate it ranks \"problem\" and \"solution\" in the top three: \"solution\" occurs once in our 540 queries, in the off-topic \"WHAT IS THE SOLUTION OF THIS PROBLEM\" that lesson 6 found inside this topic. The listing below shows the other side: on all 3,080 queries, KeyBERTInspired names the intent in 51 of 56 topics, more than any other representation, though its words are often near-synonyms (\"withdrawal, withdrawing, withdraw, withdrawl, withdrawn\").",
        "**Maximal marginal relevance** (Carbonell and Goldstein 1998) aims at the opposite problem: a list of near-synonyms. BERTopic takes the top 30 c-TF-IDF words, embeds each one and their joined string as the topic. It starts with the word most similar to the topic, then repeatedly adds the word with the best (1 − diversity) × similarity to the topic − diversity × similarity to the closest word already picked. For exchange_rate it starts with \"exchanges\" and, at diversity 0.3, never picks \"exchange\" or \"rate\": \"rate\" is 0.887 similar to \"rates\", already in. BERTopic then lists the chosen words in their c-TF-IDF order, not in the order MMR picked them.",
      ],
      formula: {
        expr: "next = argmax over unpicked w of (1 − d) · sim(w, topic) − d · max over picked v of sim(w, v)",
        symbols: [{ sym: "d", meaning: "diversity, from 0 (just the most topic-like words) to 1 (just the least redundant)" }],
        example: "With sim(card, topic) = 0.9, sim(cards, topic) = 0.85, sim(arrive, topic) = 0.6 and sim(cards, card) = 0.95, sim(arrive, card) = 0.3: after \"card\", at d = 0.5 \"cards\" scores 0.425 − 0.475 = −0.05 and \"arrive\" 0.3 − 0.15 = 0.15, so \"arrive\" is next.",
      },
      mistake: "Assuming the embedding-based representation is the better one because it uses a neural model. KeyBERTInspired compares single words with whole documents, and with fewer candidates than nr_candidate_words it can only reorder the topic's own vocabulary, off-topic words included. On all 77 intents the same setting works well, so read the words on your own data before choosing.",
      lab: { view: "words-mmr", label: "Maximal marginal relevance", task: "Pick topic 4 and raise diversity from 0 to 1. At which value do \"exchange\" and \"rate\" drop out, and which words replace them?" },
    },
    {
      heading: "Scoring topic words: NPMI and diversity",
      paragraphs: [
        "**NPMI coherence** asks whether a topic's top words occur together in documents. For each pair, log(p(a, b) / (p(a) p(b))) / −log p(a, b) is 1 if the two always occur together, 0 if they're independent and −1 if they never do; the topic's score is the mean over all pairs of its top words (Bouma 2009; Lau, Newman and Baldwin 2014 compare such measures against human judgements). **Topic diversity** (Dieng, Ruiz and Blei 2020) is the share of distinct words among all topics' top words: 1 means no word repeats across topics.",
        "The two pull in different directions, and neither measures what an analyst needs. Keeping stop words gives the best NPMI (0.262). A pair of words that never share a query scores −1, and function words share queries with almost everything: \"how\" occurs with \"exchange\" in 13 of the exchange_rate topic's 31 queries. MMR gives the best diversity (0.944) and the second-worst NPMI: the less similar words it adds share fewer queries. KeyBERTInspired is worst on both, here and on all 77 intents, even though there it names the intent most often. We computed NPMI on the same 540 queries we clustered; computed on another corpus it gives different numbers, so compare scores only within one corpus.",
        "So use the scores to catch a broken setting, such as a representation that repeats \"account\" across ten topics, not to choose the winner. Then read the topics, ideally beside a few of their documents. For our queries, c-TF-IDF with stop words removed and a short custom list is the description to beat; lesson 8 gives these words and a few documents to an LLM to write a name.",
      ],
      formula: {
        expr: "NPMI(a, b) = log(p(a, b) / (p(a) p(b))) / −log p(a, b)    diversity = |distinct top words| / |all top words|",
        symbols: [{ sym: "p(a, b)", meaning: "the share of documents that contain both a and b" }],
        example: "In four queries \"top up failed\", \"top up limit\", \"card arrived\" and \"card late\", top–up always co-occur (1) and top–card and up–card never do (−1 each): mean −1/3.",
      },
      lab: { view: "words-reps", label: "Four representations of the same topic", task: "Pick the topic you'd find hardest to name. Which representation would you show an analyst, and does its NPMI agree with you?" },
    },
  ],
  guided: "Before opening **c-TF-IDF for one topic**, predict which of topic 13's words disappear when stop words are removed. Then, before **Maximal marginal relevance**, predict whether \"exchange\" survives at diversity 0.3.",
  build: {
    id: "m07-topic-words",
    title: "Describe topics: c-TF-IDF, MMR and their scores",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("topic-words", "p1", "Count words per topic and compute BERTopic's c-TF-IDF.", ["`classes.index(t)` gives a topic's row and `col[w]` a word's column.", "`C.sum(axis=1, keepdims=True)` is each topic's total; `C.sum(axis=0)` is f; A is `int(C.sum(axis=1).mean())`."]),
      part("topic-words", "p2", "Pick topic words with maximal marginal relevance.", ["`word_sim[np.ix_(rest, picked)].max(axis=1)` is each remaining word's similarity to its closest picked word.", "`rest.pop(int(score.argmax()))` removes the winner from `rest` and returns it for `picked`."]),
      part("topic-words", "p3", "Score topic words with NPMI coherence and topic diversity.", ["Loop over `i < j` in `range(k)` and use `p(a, b)`, `p(a)` and `p(b)`.", "Diversity: flatten each topic's first k words, then `len(set(top)) / len(top)`."]),
    ],
  },
  local: [localListing("topic-words", "Four representations on all 77 intents", ["sentence-transformers", "scikit-learn", "umap-learn", "hdbscan", "bertopic"])],
  checks: [
    { id: "m07-tw-idf", prompt: "In topic 0, \"arrive\" occurs 6 times and \"long\" 7 times, yet \"arrive\" gets the higher c-TF-IDF weight. Why?", options: ["c-TF-IDF sorts words alphabetically", "All 6 uses of \"arrive\" are in topic 0, while \"long\" also occurs in other topics, so \"arrive\" gets a larger idf", "\"arrive\" is longer", "Stop words were removed"], correctIndex: 1, explanation: "idf = log(1 + A / f): f is 6 for \"arrive\" (idf 3.012) and 12 for \"long\" (idf 2.367). The share in the topic is nearly the same, so the idf decides." },
    { id: "m07-tw-stop", prompt: "After removing scikit-learn's English stop words, the top_up_limits topic is described as \"ups, limits, limit, maximum, allowed\". What happened to \"top\" and \"up\"?", options: ["They were too rare", "Both are on scikit-learn's stop-word list, so the vectorizer drops them; build your own list without them", "MMR removed them", "The topic lost those documents"], correctIndex: 1, explanation: "Stop words change only the words, not the clusters. Lists built for general English can remove domain terms." },
    { id: "m07-tw-npmi", prompt: "Keeping stop words gives the best NPMI coherence (0.262 against 0.109). Should you keep them?", options: ["Yes, higher coherence is always better", "No: function words like \"how\" share queries with most topic words, which lifts NPMI without describing the topic; use the scores to catch broken settings and read the words to choose", "Yes, because diversity is also higher", "No, because NPMI must be negative"], correctIndex: 1, explanation: "Keeping them also lowers diversity (0.867 against 0.922). No single score measures whether the words name the topic." },
  ],
  oneSentence: "c-TF-IDF describes each cluster by the words frequent in it and rare elsewhere, stop-word lists and embedding-based reranking change those words a lot, and coherence and diversity scores catch broken settings but don't replace reading the topics.",
  deeper: [
    { label: "Grootendorst (2022), BERTopic: Neural topic modeling with a class-based TF-IDF procedure", url: "https://arxiv.org/abs/2203.05794", adds: "The paper behind BERTopic: c-TF-IDF's derivation and the NPMI and diversity evaluation it uses." },
    { label: "BERTopic documentation, c-TF-IDF", url: "https://maartengr.github.io/BERTopic/getting_started/ctfidf/ctfidf.html", adds: "ClassTfidfTransformer's options: bm25_weighting and reduce_frequent_words, plus the formula." },
    { label: "BERTopic documentation, 6A. Representation Models", url: "https://maartengr.github.io/BERTopic/getting_started/representation/representation.html", adds: "KeyBERTInspired, MaximalMarginalRelevance, PartOfSpeech and how to chain representations." },
  ],
};
