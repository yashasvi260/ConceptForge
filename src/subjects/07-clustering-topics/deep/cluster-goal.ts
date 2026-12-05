import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const clusterGoal: DeepLesson = {
  why: [
    "Module 06 sorted queries into intents that someone had already defined. Usually nobody has. A bank collects thousands of messages from chat, email and app reviews, and the first question isn't \"which desk does this go to?\" but \"what are people writing about at all?\". **Clustering** answers it by grouping messages that mean similar things, with no labels. **Topic modelling** goes one step further and describes each group in words.",
    "The results get used for real decisions: which intents a new chatbot needs, which complaints are rising, which labels in a training set look wrong, which messages are odd enough for a person to read. So you need to know whether a clustering is any good, and that is harder than for a classifier. There is no right answer to compare against. Cluster 7 isn't \"wrong\" because the true label is called something else, and the same data can be grouped sensibly in more than one way.",
    "In this module we cheat on purpose to make learning possible. Our corpus is 540 real BANKING77 queries, 30 from each of 18 intents, chosen in confusable pairs before any model was run. The pipeline never sees the labels. We use them only afterwards, to score every grouping we make. That's what lets each lesson say *how much* a choice helps instead of showing a pretty plot.",
  ],
  worked: [
    { kind: "text", text: "Here are seven ways to group the same 540 queries, each scored against the 18 intents the algorithm never saw. The three scores disagree, and how they disagree is the lesson:" },
    {
      kind: "table",
      caption: "Seven groupings of the 540 queries, scored against the 18 hidden intents",
      columns: ["grouping", "clusters", "purity", "ARI", "AMI"],
      rows: [
        ["everything in one cluster", 1, 0.056, 0, 0],
        ["random, 18 clusters (mean of 20)", 18, 0.141, 0.0, 0.001],
        ["the 6 broad themes", 6, 0.333, 0.355, 0.724],
        ["k-means, k = 18", 18, 0.931, 0.877, 0.931],
        ["BERTopic defaults", 18, 0.946, 0.91, 0.949],
        ["k-means, k = 180", 180, 0.991, 0.233, 0.539],
        ["every query alone", 540, 1, 0, 0],
      ],
      source: "worked/cluster-goal.py",
    },
    { kind: "text", text: "Purity is perfect for 540 one-query clusters, which is useless. ARI gives that grouping 0. One caution about the BERTopic row: it is a single run with UMAP's random seed fixed at 42, and that seed turned out lucky. Seeds 0–4 give ARI 0.834–0.879 (mean 0.863); lesson 5 measures this spread, and lesson 9 compares every setting over all five. Now look inside the best run: it found 18 topics, but not quite the 18 intents." },
    {
      kind: "table",
      caption: "Where two confusable pairs went (BERTopic defaults)",
      columns: ["topic", "size", "true intents inside"],
      rows: [
        ["topic 0", 43, "card_arrival 29, delivery_time 14"],
        ["topic 17", 16, "delivery_time 16"],
        ["topic 2", 32, "atm_declined 29, atm_fee 3"],
        ["topic 16", 26, "atm_fee 26"],
        ["outliers", 5, "lost_phone 4, atm_fee 1"],
      ],
      source: "worked/cluster-goal.py",
    },
    { kind: "math", text: "purity = (29 + 16 + 29 + 26 + …) / 540 = 0.946: topic 0 counts its 29 card_arrival queries as right and its 14 delivery_time queries as wrong, and the 5 outliers count as wrong." },
  ],
  concept: [
    {
      heading: "Clustering is a different question from classification",
      paragraphs: [
        "A classifier learns a mapping to labels you chose. A clustering algorithm gets only the vectors and returns a **partition**: every point gets a cluster number, or for some algorithms the number −1, meaning \"noise, no cluster\". The numbers are names, not meanings. Cluster 3 in one run and cluster 11 in the next can be the same group, so you never compare cluster ids directly.",
        "What counts as a cluster is a choice the algorithm makes for you. k-means assumes compact round groups and a number k you give it. Density methods (lesson 6) call any crowded region a cluster and leave sparse points out. And the right granularity depends on the use. For staffing a contact centre, \"card delivery\" may be one topic. For writing chatbot answers, \"my card hasn't arrived\" and \"how long does delivery take?\" need different replies. Our 18 intents sit inside 6 broad themes, so both answers exist in the same data.",
        "That's why the lessons score every clustering against the intents *and* read the clusters. A number says how close a grouping is to one reference. Reading members says whether a disagreement is a mistake or a different, still useful, way to cut the data.",
      ],
      mistake: "Treating cluster ids as labels: \"cluster 3 is fees\" holds only for that run. Change a seed or a parameter and the numbering changes. Name clusters from their contents every time.",
      lab: { view: "goal-table", label: "Contingency table", task: "Find the topic that holds two intents. Which intent is split across two topics, and does that look like a mistake or a coarser but sensible grouping?" },
    },
    {
      heading: "Purity, and why it can't be used alone",
      paragraphs: [
        "The simplest score counts, for each cluster, the points that share the cluster's most common label, adds those up and divides by all points. It reads the **contingency table**: rows are clusters, columns are true labels, each cell counts the points that have both. Purity takes the largest cell of each row. Noise points belong to no cluster, so they count as wrong.",
        "Purity is easy to explain and easy to game. Splitting a cluster can never lower it, so more clusters always look better, and one point per cluster scores a perfect 1. In the table, k-means with k = 180 reaches 0.991 by cutting each intent into about ten pieces. Purity only asks whether each cluster is clean. It never asks whether each intent stayed together.",
        "You can ask that second question too. Swap rows and columns and you get **inverse purity**: for each label, how much of it landed in its main cluster. The scores below ask both questions at once.",
      ],
      formula: {
        expr: "purity = (1 / N) · Σ_clusters max_label n(cluster, label)",
        symbols: [
          { sym: "N", meaning: "all points, including noise" },
          { sym: "n(cluster, label)", meaning: "points in this cluster with this true label: one cell of the contingency table" },
        ],
        example: "Default BERTopic: the row maxima add up to 511 of 540, so purity = 0.946.",
      },
      mistake: "Comparing purity across runs with different numbers of clusters. More clusters always means higher purity. Compare at the same k, or use ARI or AMI.",
      lab: { view: "goal-scores", label: "Three scores", task: "Pick k-means and drag k from 18 to 180. Purity rises the whole way. Where do ARI and AMI peak?" },
    },
    {
      heading: "Pair-counting: the adjusted Rand index",
      paragraphs: [
        "The **Rand index** looks at every pair of points. A pair is handled correctly if both groupings agree on it: same cluster and same label, or different clusters and different labels. The plain Rand index is the share of pairs handled correctly. On our data even random grouping scores about 0.9, because most pairs differ in both, so it says very little.",
        "The **adjusted Rand index** (ARI, Hubert and Arabie 1985) subtracts what chance would give with the same cluster sizes, and rescales so that identical groupings score 1. Random groupings then score about 0, as our 20 random runs do (mean 0.0002). A grouping can even score below 0, worse than chance. One cluster and 540 singletons both get exactly 0: neither says anything about which pairs belong together.",
        "Only three sums of the contingency table are needed: pairs that share a cell, pairs that share a row (a cluster) and pairs that share a column (a label). You'll build it from exactly that. HDBSCAN's noise points are usually treated as one more cluster, which is what scikit-learn does when you pass −1 as a label. Say whether you did this, or whether you scored only the clustered points and reported the noise share beside it.",
      ],
      formula: {
        expr: "ARI = (index − expected) / (max − expected)    index = Σ C(n_ij, 2)    expected = Σ C(a_i, 2) · Σ C(b_j, 2) / C(N, 2)    max = ½ (Σ C(a_i, 2) + Σ C(b_j, 2))",
        symbols: [
          { sym: "C(n, 2)", meaning: "pairs among n items, n(n − 1)/2" },
          { sym: "n_ij", meaning: "points in cluster i with label j" },
          { sym: "a_i, b_j", meaning: "row sums (cluster sizes) and column sums (label sizes)" },
        ],
        example: "Clusters [0, 1, 0, 1] against labels [0, 0, 1, 1]: index 0, expected 2 · 2 / 6 = 0.667, max 2, so ARI = −0.667 / 1.333 = −0.5.",
      },
      lab: { view: "goal-scores", label: "Three scores", task: "Compare the 6 broad themes with k-means k = 18. Why does AMI rate the themes so much higher than ARI does?" },
    },
    {
      heading: "Information: AMI, and scoring without any labels",
      paragraphs: [
        "**Mutual information** measures how much knowing a point's cluster tells you about its label. The **adjusted** version (AMI, Vinh et al. 2010) again removes chance and scales to 1. AMI is gentler than ARI on a grouping that's coarser but consistent. The 6 themes never mix intents across themes, so knowing a point's theme removes a lot of uncertainty about its intent, and AMI gives 0.724 while ARI gives 0.355. Report both and the gap tells you something: here, structure at a different granularity.",
        "In real use you have no labels at all. The usual internal score is the **silhouette** (Rousseeuw 1987). For each point, a is its mean distance to the rest of its own cluster and b its mean distance to the nearest other cluster. The point's score (b − a) / max(a, b) is near 1 when it sits deep in its cluster and below 0 when it would fit better elsewhere. The silhouette needs only the vectors.",
        "But it measures geometry, not meaning. On MiniLM vectors even the true 18 intents only score 0.336, because short queries about related things sit close together. Silhouette rewards round, well-separated groups, and real topics often aren't. In the next lessons it peaks at k = 16, not 18. Use it to compare settings on the same data, and then read the clusters.",
      ],
      mistake: "Picking the number of clusters by silhouette alone and calling it the number of topics. It picks the best-separated geometry, which on real text is often a few merged topics.",
      lab: { view: "goal-silhouette", label: "Silhouette vs ARI", task: "Find the k with the best silhouette and the k with the best ARI. How far apart are they, and which could you compute without labels?" },
    },
  ],
  guided: "Before opening **Three scores**, predict what purity, ARI and AMI do as k-means goes from k = 18 to k = 180 clusters. Then check, and explain why purity alone would have chosen 180.",
  build: {
    id: "m07-cluster-goal",
    title: "Score a clustering against hidden labels",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("cluster-goal", "p1", "Build the contingency table (clusters × labels, noise left out) and purity.", ["`np.bincount(truth[clusters == c], minlength=...)` counts one cluster's labels.", "Purity divides by ALL points, so noise points count as wrong."]),
      part("cluster-goal", "p2", "Compute the adjusted Rand index from the contingency table.", ["`a` comes from the row sums, `b` from the column sums, each passed through `pairs`.", "expected = a · b / pairs(N); max = (a + b) / 2."]),
      part("cluster-goal", "p3", "Write the silhouette with cosine distance: a score that needs no labels.", ["Exclude the point itself from `a`: divide by size − 1.", "`b` is the smallest MEAN distance to any other cluster."]),
    ],
  },
  local: [localListing("cluster-scores", "k-means on all 77 intents, scored with scikit-learn", ["sentence-transformers", "scikit-learn"])],
  checks: [
    { id: "m07-cg-purity", prompt: "A colleague reports purity 0.99 for their clustering of 540 queries. What do you ask first?", options: ["Nothing: 0.99 is excellent", "How many clusters: purity rises as clusters get smaller, and one query per cluster scores 1", "Which embedding model they used", "Whether they removed stop words"], correctIndex: 1, explanation: "k-means with k = 180 reaches purity 0.991 on our data with ARI only 0.233. Purity never penalises cutting a topic into pieces." },
    { id: "m07-cg-ari-zero", prompt: "Both \"all 540 queries in one cluster\" and \"every query alone\" get ARI 0. Why?", options: ["ARI is broken for extreme cases", "Neither grouping says anything about which pairs belong together beyond chance", "They are both perfectly correct", "ARI ignores cluster sizes"], correctIndex: 1, explanation: "ARI subtracts the agreement chance would give with the same cluster sizes. Both extremes agree with the labels exactly as much as chance would." },
    { id: "m07-cg-silhouette", prompt: "Without labels, silhouette is best at k = 16 on data with 18 real intents. What does that tell you?", options: ["There are 16 topics", "16 groups are the best-separated geometry; read the clusters to see which intents merged", "The embedding is broken", "Use k = 16 for routing"], correctIndex: 1, explanation: "Silhouette measures separation, not meaning. Confusable intents sit close together, so merging them improves the geometry." },
  ],
  oneSentence: "A clustering is a partition with arbitrary cluster names: score it with ARI and AMI against labels when you have some, with the silhouette when you don't, never with purity alone, and always read the clusters too.",
  deeper: [
    { label: "Vinh, Epps & Bailey 2010, Information Theoretic Measures for Clusterings Comparison", url: "https://jmlr.org/papers/v11/vinh10a.html", adds: "Why scores need adjusting for chance, and when to prefer AMI over ARI." },
    { label: "scikit-learn, Clustering performance evaluation", url: "https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation", adds: "Exact definitions of ARI, AMI, homogeneity, completeness and the silhouette." },
  ],
};
