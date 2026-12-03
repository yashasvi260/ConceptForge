import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const embedDocs: DeepLesson = {
  why: [
    "Every clustering method in this module works on vectors, not text. The vector for each query is fixed before any clustering starts. If two queries about different things end up close together, no choice of k, density or seed will separate them later. Choosing the embedding is the biggest decision in the pipeline, and the easiest one to skip.",
    "Module 02 introduced sentence embeddings and Module 06 used them to classify. Clustering asks something slightly different of them. A classifier learns which directions matter for its labels and can ignore the rest. A clustering algorithm has no labels, so it treats every direction as meaningful and simply groups whatever is close. The space has to put things together that a person would put together.",
    "So before clustering anything, we test the embedding on its own. The check is simple: take a query's ten nearest neighbours and count how many share its intent. On our 540 queries that one number ranks four embeddings in almost the same order as the clustering they lead to. It's cheap, needs only a small labelled sample, and tells you where clustering will struggle before you run it.",
  ],
  worked: [
    { kind: "text", text: "We embedded the same 540 queries four ways: TF-IDF (one dimension per word) and three sentence-embedding models. For each, we counted how often a query's 10 nearest neighbours share its intent, then ran k-means with k = 18 from five seeds and scored the clusters against the hidden intents:" },
    {
      kind: "table",
      caption: "Four ways to embed the 540 queries, scored before and after k-means (k = 18, 5 seeds)",
      columns: ["embedding", "dimensions", "10-NN agreement", "k-means ARI (mean)", "ARI range", "AMI (mean)"],
      rows: [
        ["TF-IDF (word counts)", 553, 0.656, 0.38, "0.287–0.424", 0.637],
        ["all-MiniLM-L6-v2", 384, 0.937, 0.822, "0.779–0.877", 0.91],
        ["all-mpnet-base-v2", 768, 0.942, 0.818, "0.736–0.872", 0.911],
        ["bge-small-en-v1.5", 384, 0.951, 0.881, "0.852–0.897", 0.939],
      ],
      source: "worked/embed-docs.py",
    },
    { kind: "text", text: "TF-IDF is far behind. To see why, compare all pairs of queries. Same-intent pairs should be similar and different-intent pairs not:" },
    {
      kind: "table",
      caption: "All 145,530 pairs of queries: same intent vs different intents",
      columns: ["pair", "pairs", "share no word", "TF-IDF cosine (mean)", "MiniLM cosine (mean)"],
      rows: [
        ["same intent", 7830, "7.9%", 0.196, 0.614],
        ["different intents", 137700, "36.5%", 0.044, 0.167],
      ],
      source: "worked/embed-docs.py",
    },
    { kind: "math", text: "\"I can't get the top-up to work! What's going on here.\" and \"Why isn't my topup working?\" share no word (top-up splits into \"top\" and \"up\", topup stays one token): TF-IDF cosine 0, MiniLM cosine 0.847. \"What do I have to do to get my PIN unblocked?\" and \"What do I have to do to change my pin?\" are different intents: TF-IDF 0.667." },
    { kind: "text", text: "MiniLM's neighbours aren't perfect either. Its mistakes concentrate in the confusable pairs we chose:" },
    {
      kind: "table",
      caption: "The five intents whose MiniLM neighbours go wrong most",
      columns: ["intent", "agreement", "wrong neighbours (of 300)", "most often from"],
      rows: [
        ["delivery_time", 0.77, 69, "card_arrival (69)"],
        ["card_arrival", 0.8, 60, "delivery_time (50)"],
        ["top_up_failed", 0.87, 39, "top_up_limits (9)"],
        ["atm_declined", 0.88, 36, "atm_fee (23)"],
        ["lost_phone", 0.903, 29, "forgot_passcode (21)"],
      ],
      source: "worked/embed-docs.py",
    },
  ],
  concept: [
    {
      heading: "Words or meaning: two ways to turn a query into a vector",
      paragraphs: [
        "**TF-IDF** gives every word in the vocabulary its own dimension. A query's value on a dimension is high when the word appears in the query (term frequency) and is rare across all queries (inverse document frequency). Common words like \"my\" get little weight; \"refund\" gets a lot. The vector is long and almost all zeros: 634 dimensions for our queries, or 553 in the table, which also drops common English stop words.",
        "Its weakness for clustering is that it only sees words. Two queries with no word in common get cosine 0, however close their meaning: 7.9% of same-intent pairs share no word at all. And queries that share a template look alike even when they ask different things: the PIN pair above scores 0.667. On short texts like support queries both problems are common.",
        "A **sentence embedding** model is a transformer that reads the whole query and returns one fixed-length vector. all-MiniLM-L6-v2 (6 layers, 384 dimensions, about 23 million parameters) averages its token vectors (mean pooling). bge-small-en-v1.5 (12 layers, 384 dimensions, about 33 million) uses the vector of its first token. What makes them useful is how they're fine-tuned: on large sets of sentence pairs, pulling paraphrases together and pushing unrelated pairs apart (the Sentence-BERT recipe, Reimers and Gurevych 2019). That's why \"topup not working\" lands next to \"can't get the top-up to work\".",
      ],
      formula: {
        expr: "tfidf(w, q) = (1 + ln count(w, q)) · (ln((1 + N) / (1 + df(w))) + 1), then each row scaled to length 1",
        symbols: [
          { sym: "count(w, q)", meaning: "times word w appears in query q (the 1 + ln form stops repeats from dominating)" },
          { sym: "N, df(w)", meaning: "number of queries, and how many of them contain w" },
        ],
        example: "\"card\" appears in 2 of 3 tiny documents: idf = ln(4/3) + 1 = 1.288. In \"card card arrived\" its tf is 1 + ln 2 = 1.693.",
      },
      lab: { view: "embed-neighbours", label: "Nearest neighbours", task: "Pick top_up_failed and switch between MiniLM and TF-IDF. Find a query whose TF-IDF neighbours come from another intent because they share a word like \"top\" or \"card\"." },
    },
    {
      heading: "Cosine similarity, and why there's no universal threshold",
      paragraphs: [
        "Embedding models are trained so that the **angle** between vectors carries the meaning, not their length. Cosine similarity measures that angle: 1 means the same direction, 0 means unrelated. If you scale every vector to length 1 once (`normalize_embeddings=True` in sentence-transformers), the cosine is just the dot product, and one matrix product gives all pairs at once.",
        "Normalising also matters for k-means, which uses Euclidean distance. For unit vectors, squared distance is 2 − 2 · cosine, so \"nearest by distance\" and \"most similar by cosine\" become the same ranking. Without normalising, longer vectors pull the centroids around for reasons unrelated to meaning.",
        "On average, MiniLM puts same-intent pairs at 0.614 and different-intent pairs at 0.167. But the two distributions overlap: many different-intent pairs score higher than many same-intent pairs. And the numbers belong to the model. TF-IDF's same-intent mean is 0.196, a value MiniLM gives to unrelated pairs. A rule like \"above 0.5 means same topic\" doesn't carry over to a different model, so check the scale of each new model on your own pairs.",
      ],
      formula: {
        expr: "cos(a, b) = a · b / (‖a‖ ‖b‖)    for unit vectors: ‖a − b‖² = 2 − 2 cos(a, b)",
        symbols: [
          { sym: "a · b", meaning: "dot product, the sum of element-wise products" },
          { sym: "‖a‖", meaning: "length of a, √(a · a)" },
        ],
        example: "The two top-up queries: cosine 0.847, so squared distance 2 − 1.694 = 0.306.",
      },
      mistake: "Copying a similarity threshold from one model to another, or from a blog post. Each model has its own scale: measure same-topic and different-topic pairs on your data first.",
      lab: { view: "embed-pairs", label: "Pair similarities", task: "Compare the two histograms for MiniLM, then for TF-IDF. For which method do the same-intent and different-intent distributions overlap less?" },
    },
    {
      heading: "Test the embedding before you cluster: neighbour agreement",
      paragraphs: [
        "If a query's nearest neighbours mostly share its meaning, any reasonable clustering of that space will put them together. If they don't, no clustering can. So the cheapest useful test of an embedding is **k-nearest-neighbour agreement**: for each query, the share of its k nearest neighbours with the same label, averaged over all queries. It needs no clustering, no k and no seed.",
        "On our data it ranks the embeddings almost exactly as k-means ARI does: TF-IDF 0.656 → ARI 0.38, MiniLM 0.937 → 0.822, bge-small 0.951 → 0.881. The exception is mpnet, slightly ahead of MiniLM on neighbours and slightly behind on ARI, and its ARI range across seeds (0.736–0.872) covers MiniLM's whole range. A difference that small isn't a ranking.",
        "You need labels for this, but only for a sample. Hand-label 200 queries and compute agreement among them. Without any labels, read the neighbours of 20 random queries. Break the score down by label too. delivery_time scores 0.77 and loses its neighbours to card_arrival. Read them: \"How long does it take for me to get my new card?\" is labelled card_arrival, \"How long does it take for the card to come?\" delivery_time. The labels themselves overlap, so no embedding can score 1, and a clustering that merges these two intents isn't really wrong.",
      ],
      formula: {
        expr: "agreement@k = (1 / N) · Σ_q |{ n ∈ kNN(q) : label(n) = label(q) }| / k",
        symbols: [
          { sym: "kNN(q)", meaning: "the k most cosine-similar other queries (q itself excluded)" },
          { sym: "N", meaning: "queries scored" },
        ],
        example: "MiniLM, k = 10: 5,061 of the 5,400 neighbour slots share the query's intent, so 0.937.",
      },
      mistake: "Blaming the clustering algorithm when the embedding has already put two topics together. Check neighbour agreement per label first: if delivery_time's neighbours are card_arrival queries, no parameter tuning will split them cleanly.",
      lab: { view: "embed-neighbours", label: "Nearest neighbours", task: "Pick delivery_time with MiniLM and step through its queries. How many of the wrong neighbours would you label card_arrival yourself?" },
    },
    {
      heading: "Choosing a model: benchmarks, size and your own data",
      paragraphs: [
        "Start from a benchmark. **MTEB** (Muennighoff et al. 2022) scores embedding models on 8 task types over 58 datasets, and clustering is one of them. Its clustering protocol is close to ours: embed the texts, run mini-batch k-means with k set to the true number of labels, and score with the V-measure, an information score like AMI but without the chance correction. The paper's main finding is that no single model wins every task, so look at the clustering column, and at datasets that look like yours (short queries, not long articles), rather than the overall average.",
        "Then weigh the cost. all-mpnet-base-v2 has about 110 million parameters and 768 dimensions, about five times MiniLM's parameters, twice its layers and twice its memory per vector. On these queries it buys nothing. bge-small-en-v1.5 is only a little larger than MiniLM and does clearly better: its worst k-means seed (ARI 0.852) beats MiniLM's mean. Also check input length. MiniLM cuts inputs at 256 tokens, so longer documents must be split or summarised before embedding.",
        "Finally, measure on your own labelled sample, as in the worked table. This module keeps MiniLM even though bge-small scores higher, because MiniLM is BERTopic's default for English and we fixed the defaults before looking at any scores. Choosing the model with the highest score on the same labels you then report would make every later number look better than it is. Lesson 9 swaps the model in, which takes one argument.",
      ],
      mistake: "Picking the model at the top of a leaderboard's overall average. The average mixes retrieval, classification and other tasks, and long-document datasets with short ones. Read the clustering scores, then confirm on a sample of your own data.",
      lab: { view: "embed-compare", label: "Compare embeddings", task: "Switch the score between 10-NN agreement and k-means ARI. Does the ranking change, and is any gap smaller than the seed range?" },
    },
  ],
  guided: "Before opening **Nearest neighbours**, pick a query from top_up_failed and predict how many of its 10 neighbours share its intent with TF-IDF and with MiniLM. Then check, and find one TF-IDF neighbour that matched on words but not meaning.",
  build: {
    id: "m07-embed-docs",
    title: "Test an embedding with its nearest neighbours",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("embed-docs", "p1", "Find each query's 10 nearest neighbours by cosine similarity, leaving the query itself out.", ["Normalise the rows once; then `U @ U.T` holds every pair's cosine.", "`np.fill_diagonal(S, -np.inf)` stops a row from picking itself; `np.argsort(-S, axis=1)` sorts most similar first."]),
      part("embed-docs", "p2", "Measure neighbour-label agreement overall and per intent, and find which intent steals another's neighbours.", ["`y[nn]` has the same shape as `nn` and holds the neighbours' labels.", "For `confused_with`, drop the label itself before `np.bincount(...).argmax()`."]),
      part("embed-docs", "p3", "Build TF-IDF from scratch and compare its neighbours with MiniLM's.", ["Sublinear tf: `1 + np.log(count)` where count > 0, else 0.", "df counts queries containing the word, not total occurrences. Smoothed idf: ln((1 + N) / (1 + df)) + 1."]),
    ],
  },
  local: [localListing("embed-compare", "TF-IDF vs MiniLM vs bge-small on all 77 intents", ["sentence-transformers", "scikit-learn"])],
  checks: [
    { id: "m07-ed-tfidf-zero", prompt: "\"Why isn't my topup working?\" and \"I can't get the top-up to work!\" get TF-IDF cosine 0. Why?", options: ["TF-IDF ignores short queries", "They share no token: \"topup\" is one token, \"top-up\" is two others, so no dimension is non-zero in both", "The idf of \"working\" is zero", "Cosine is always 0 for different lengths"], correctIndex: 1, explanation: "TF-IDF compares words, not meaning. 7.9% of our same-intent pairs share no word at all and all of them score exactly 0. MiniLM gives this pair 0.847." },
    { id: "m07-ed-agreement", prompt: "delivery_time's MiniLM neighbour agreement is 0.77, and almost all wrong neighbours are card_arrival. What should you expect from clustering?", options: ["HDBSCAN will separate them if tuned", "The two intents will tend to merge or swap queries; read the neighbours to judge whether one topic is acceptable", "Clustering will ignore those queries", "Nothing: neighbour agreement doesn't affect clustering"], correctIndex: 1, explanation: "Clustering can only group what the embedding puts close. Lesson 1's best run did merge part of delivery_time into card_arrival's topic, and some queries could carry either label." },
    { id: "m07-ed-choose", prompt: "MiniLM: k-means ARI 0.822 (seed range 0.779–0.877). mpnet: 0.818 (0.736–0.872), with about 5× the parameters. Which do you pick for this data?", options: ["mpnet: bigger models are better", "MiniLM: the difference is far inside the seed spread, and it's much cheaper", "Neither: use TF-IDF", "mpnet: 768 dimensions keep more information"], correctIndex: 1, explanation: "A 0.004 gap is noise next to a 0.1 seed range. Without a real gain, the smaller model wins on cost. bge-small, whose worst seed beats MiniLM's mean, is a real improvement." },
  ],
  oneSentence: "The embedding fixes what clustering can find: test it first with nearest-neighbour agreement on a labelled sample, normalise for cosine, and choose by the benchmark's clustering scores and your own data, not by size.",
  deeper: [
    { label: "Muennighoff et al. 2022, MTEB: Massive Text Embedding Benchmark", url: "https://arxiv.org/abs/2210.07316", adds: "How embedding models are compared on clustering and seven other task types, and why no single model wins all of them." },
    { label: "Reimers & Gurevych 2019, Sentence-BERT", url: "https://arxiv.org/abs/1908.10084", adds: "Why raw BERT vectors make poor sentence embeddings, and the siamese fine-tuning that fixes it." },
    { label: "MTEB leaderboard", url: "https://huggingface.co/spaces/mteb/leaderboard", adds: "Current models sorted by their clustering score, with size and dimensions alongside." },
  ],
};
