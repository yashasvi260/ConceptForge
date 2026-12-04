import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const hdbscan: DeepLesson = {
  why: [
    "k-means needed k, and it put every query in some cluster. HDBSCAN (Campello, Moulavi and Sander 2013) needs neither. It looks for regions where points are packed more tightly than around them, decides how many there are from the data, and labels points that belong to no such region as noise. That's why BERTopic uses it by default: you don't know how many topics a pile of documents holds, and some documents don't fit any.",
    "It has one main setting, min_cluster_size, which BERTopic calls min_topic_size. That setting decides more than its name suggests. On our queries, sizes 10 to 20 find 15 to 18 clusters, while 30 finds 7. HDBSCAN's noise also means something different from what people assume. After UMAP, the off-topic query that k-means forced into a cluster in lesson 3 sits comfortably inside a topic.",
    "This lesson builds HDBSCAN's first steps from scratch: core distances, mutual reachability and the minimum spanning tree. You'll cut the tree yourself, see why no single cut does as well as HDBSCAN, and measure what its noise label catches and what it misses.",
  ],
  worked: [
    { kind: "text", text: "First, the main setting. The left half is HDBSCAN on the default UMAP space (and the mean over five UMAP seeds); the right half uses the leaf selection method instead of EOM:" },
    {
      kind: "table",
      caption: "min_cluster_size: EOM on the default UMAP space (seed 42), EOM over five UMAP seeds, and leaf",
      columns: ["min_cluster_size", "clusters", "noise", "ARI", "ARI, 5 seeds", "leaf clusters", "leaf noise", "leaf ARI"],
      rows: [
        [5, 24, "2.0%", 0.737, 0.796, 40, "19.4%", 0.355],
        [10, 18, "0.9%", 0.91, 0.863, 20, "3.1%", 0.863],
        [15, 16, "0.0%", 0.834, 0.84, 18, "2.4%", 0.895],
        [20, 15, "0.0%", 0.826, 0.812, 17, "3.3%", 0.884],
        [30, 7, "16.7%", 0.554, 0.506, 7, "16.7%", 0.554],
        [40, 7, "16.7%", 0.554, 0.506, 7, "16.7%", 0.554],
        [60, 3, "29.3%", 0.261, 0.267, 3, "29.3%", 0.261],
        [90, 2, "55.7%", 0.136, 0.21, 2, "55.7%", 0.136],
      ],
      source: "worked/hdbscan.py",
    },
    { kind: "text", text: "Next, why HDBSCAN builds a tree at all. Each row cuts the minimum spanning tree you'll build at one height, keeping groups of at least 10 queries. The last row is HDBSCAN's own choice:" },
    {
      kind: "table",
      caption: "One cut through the tree vs HDBSCAN choosing each cluster at its own height",
      columns: ["clustering", "clusters", "noise", "ARI"],
      rows: [
        ["one cut at 0.3", 17, "17.8%", 0.66],
        ["one cut at 0.4", 18, "9.4%", 0.819],
        ["one cut at 0.5", 17, "5.2%", 0.838],
        ["one cut at 0.55", 17, "4.1%", 0.848],
        ["one cut at 0.6", 16, "2.2%", 0.82],
        ["one cut at 0.8", 16, "0.0%", 0.834],
        ["one cut at 1.0", 15, "0.0%", 0.788],
        ["HDBSCAN (EOM, min_cluster_size 10)", 18, "0.9%", 0.91],
      ],
      source: "worked/hdbscan.py",
    },
    { kind: "text", text: "Finally, what noise catches. These are the six queries HDBSCAN finds least typical on the raw 384-D vectors (highest GLOSH outlier score), and what happens to them after UMAP:" },
    {
      kind: "table",
      caption: "Outliers before and after UMAP: the six least typical queries in 384-D (HDBSCAN, min_cluster_size 10)",
      columns: ["query", "intent", "GLOSH in 384-D", "label in 384-D", "GLOSH after UMAP", "label after UMAP"],
      rows: [
        ["WHAT IS THE SOLUTION OF THIS PROBLEM", "card_arrival", 0.535, "noise", 0.213, "cluster (exchange_rate)"],
        ["My daughter needs an acount.", "age_limit", 0.484, "noise", 0, "cluster (age_limit)"],
        ["why do I need to show ID", "verify_identity", 0.446, "noise", 0.147, "cluster (verify_identity)"],
        ["Can you explain the various transaction times shown on my statement?", "charged_twice", 0.445, "noise", 0.588, "cluster (charged_twice)"],
        ["Is it possible to access my phone from the hotel/", "lost_phone", 0.442, "noise", 0.6, "cluster (lost_phone)"],
        ["I can't add any more money.", "top_up_failed", 0.442, "noise", 0.245, "cluster (mobile_wallet)"],
      ],
      source: "worked/hdbscan.py",
    },
  ],
  concept: [
    {
      heading: "Density as a distance: core distance and mutual reachability",
      paragraphs: [
        "HDBSCAN measures how dense the space around a point is by its **core distance**: the distance to its min_samples-th nearest other point. min_samples defaults to min_cluster_size, so with BERTopic's settings it's the 10th nearest. A point inside a tight group has a small core distance; a point on its own has a large one. In our UMAP space the mean core distance is 0.232.",
        "It then replaces every distance with the **mutual reachability distance**: the largest of the two points' core distances and the distance between them. For two points in a dense region this is just their distance. A point in a sparse region is pushed away from everything, as far as its own core distance. Isolated points and thin bridges between groups end up far from the rest, while dense groups keep their shape.",
        "One detail matters if you compare libraries. The hdbscan library counts min_samples without the point itself. scikit-learn's HDBSCAN counts the point itself, so the same number means one neighbour fewer. BERTopic uses the hdbscan library when it's installed and falls back to scikit-learn's otherwise.",
      ],
      formula: {
        expr: "core(a) = distance to a's min_samples-th nearest other point    mreach(a, b) = max(core(a), core(b), d(a, b))",
        symbols: [{ sym: "min_samples", meaning: "defaults to min_cluster_size (10 in BERTopic)" }],
        example: "Points at 0, 1, 2 and 10 with min_samples 2: cores 2, 1, 2 and 9, so mreach(0, 1) = max(2, 1, 1) = 2 and mreach(2, 10) = 9.",
      },
      lab: { view: "hdbscan-cut", label: "One cut through the tree", task: "Set the cut low (0.2–0.3). Which queries turn grey first, the ones inside the clumps or the ones between them?" },
    },
    {
      heading: "A tree of clusters, and choosing from it",
      paragraphs: [
        "Join all points with the **minimum spanning tree** of the mutual reachability distances: the 539 edges with the smallest total that still connect all 540 queries. Now remove every edge longer than some ε. The pieces that remain are clusters at density level ε, and pieces smaller than min_cluster_size count as noise. That's DBSCAN with that ε (as DBSCAN*). Our best single cut, at 0.55, reaches ARI 0.848. HDBSCAN gets 0.910 because it doesn't use one ε. Our intents aren't equally dense: the median core distance per intent ranges from 0.16 to 0.46, so a cut tight enough to split the dense intents breaks the loose ones apart.",
        "HDBSCAN keeps every cut instead. Lowering ε from the top splits the data into smaller and smaller pieces; with λ = 1/ε, a piece is born at some λ and its points leave it, one by one or as a new sub-cluster, at higher λ. The **condensed tree** keeps only real splits, where both sides have at least min_cluster_size points; a smaller piece breaking off just counts as points leaving. Each cluster's **stability** adds up how long its points stayed in it: Σ (λ_p − λ_birth). **Excess of mass** (EOM) then picks the set of clusters with the largest total stability, never a cluster together with one of its own sub-clusters. Each cluster is chosen at the density that suits it.",
        "The hdbscan library builds only an approximate spanning tree by default (`approx_min_span_tree=True`), for speed. On our data its tree weighs 243.46 against 231.45 for the exact one, and the clusters barely change.",
      ],
      formula: {
        expr: "stability(C) = Σ_{p ∈ C} (λ_p − λ_birth(C))    λ = 1 / ε",
        symbols: [
          { sym: "λ_birth(C)", meaning: "the density level at which C splits off as its own cluster" },
          { sym: "λ_p", meaning: "the level at which point p leaves C (as noise or into a sub-cluster)" },
        ],
        example: "A cluster of 10 born at λ = 2 splits at λ = 3 into two clusters of 5, so its own stability is 10 × (3 − 2) = 10. If the two last until λ = 8 and λ = 6 they score 5 × 5 = 25 and 5 × 3 = 15; 40 > 10, so EOM keeps the two.",
      },
      mistake: "Running DBSCAN with one ε on groups of different densities, and tuning ε until the cluster count looks right. One cut can't fit a dense group and a loose group at once. On UMAP output DBSCAN comes closer than you'd expect (ARI 0.834 to 0.839 for ε between 0.3 and 0.8), because UMAP evens out density, but it still trails HDBSCAN.",
      lab: { view: "hdbscan-cut", label: "One cut through the tree", task: "Move the cut from 0.3 to 1.0. Find the best cut's ARI and compare it with HDBSCAN's. At which cut do two intents first merge?" },
    },
    {
      heading: "min_cluster_size, min_samples and leaf",
      paragraphs: [
        "min_cluster_size is the smallest group HDBSCAN will call a cluster. Below it, the result changes gradually: size 5 finds 24 clusters, 10 finds 18, and 15 and 20 find 16 and 15 by merging the closest intents. Averaged over five UMAP seeds, 10 scores best (0.863). Then the result collapses: at 30 HDBSCAN finds 7 clusters and calls 16.7% noise. Each intent has exactly 30 queries, so a cluster for one intent must keep all 30 of them. Lose one to a neighbour and the rest is too small, so it can only survive merged into a broad group. On all 77 intents, with 40 queries each, ARI peaks at size 20 and halves at 40.",
        "min_samples is a separate knob that only changes the core distances. Raising it makes density estimates smoother and more conservative: at min_samples 1 (with min_cluster_size 10), HDBSCAN finds 20 clusters with no noise; at 30 it finds 7. Leaving it equal to min_cluster_size, the default, is a reasonable start.",
        "The **leaf** method picks the smallest clusters at the bottom of the condensed tree instead of the most stable ones. That gives more, smaller and purer clusters, and more noise. On our queries leaf beats EOM at sizes 15 and 20 (0.895 and 0.884 against 0.834 and 0.826), but at size 5 it finds 40 clusters and calls 19.4% noise. On all 77 intents EOM wins at every size.",
      ],
      mistake: "Setting min_cluster_size from the number of documents (\"1% of the corpus\") without asking how big the smallest topic you care about is. It has to be clearly smaller than that: here, 30 for 30-query intents merges them into 7 broad groups.",
      lab: { view: "hdbscan-size", label: "min_cluster_size", task: "Step from 10 up to 30. Where do the clusters start merging, and what happens at 30? Compare the live ARI with the five-seed mean." },
    },
    {
      heading: "What noise means, and what it misses",
      paragraphs: [
        "HDBSCAN labels a point noise when it never belongs to a selected cluster. GLOSH (Campello et al. 2015) grades this: a point's score is 1 − λ_p / λ_max of its cluster, near 0 for points in the densest part and near 1 for points that only join from far away. In the default run 5 queries (0.9%) are noise. Four are lost_phone queries about not being able to use the app, the borderline between lost_phone and forgot_passcode. They aren't junk. They're the queries an analyst would want to look at.",
        "The truly off-topic query, \"WHAT IS THE SOLUTION OF THIS PROBLEM\", is not noise. On the raw 384-D vectors it's the least typical query of all (GLOSH 0.535) and HDBSCAN calls it noise. After UMAP it sits inside the exchange_rate cluster with GLOSH 0.213. Lesson 5's graph explains why: UMAP gives every point weight 1 to its nearest neighbour, so even an isolated query is pulled into the nearest clump. All six least typical queries in 384-D land in clusters after UMAP. On the raw vectors noise isn't selective either: HDBSCAN calls 26% of all queries noise there.",
        "So in BERTopic's pipeline, noise mostly marks queries between topics. Lesson 9 covers what BERTopic does with them (`reduce_outliers`). If you need off-topic detection, score it in the original space, for example by the similarity to the nearest other document: 0.20 for that query against a median of 0.87.",
      ],
      formula: {
        expr: "GLOSH(p) = 1 − λ_p / λ_max(C)",
        symbols: [{ sym: "λ_max(C)", meaning: "the highest density level any point of p's cluster reaches" }],
        example: "A point that leaves its cluster at λ = 2 when the cluster's densest point lasts to λ = 8 scores 1 − 2/8 = 0.75.",
      },
      mistake: "Treating HDBSCAN's noise as the off-topic documents, or its topics as free of them. After UMAP, noise mostly marks documents between two topics, and an off-topic document can sit inside a topic. Check outliers in the original embedding space.",
      lab: { view: "hdbscan-noise", label: "The least typical queries", task: "Read the 10 queries with the highest GLOSH scores. Which would you call off-topic, which borderline, and which are simply unusual wordings of their intent?" },
    },
  ],
  guided: "Before opening **min_cluster_size**, predict what happens when min_cluster_size reaches 30, the size of every intent. Then, before **The least typical queries**, predict whether \"WHAT IS THE SOLUTION OF THIS PROBLEM\" is labelled noise after UMAP.",
  build: {
    id: "m07-hdbscan",
    title: "Build HDBSCAN's tree and cut it",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("hdbscan", "p1", "Compute core distances and the mutual reachability distance.", ["After `np.sort(D, axis=1)`, column 0 is the point itself, so column `min_samples` is the min_samples-th nearest OTHER point.", "`np.maximum` works elementwise: combine the distance matrix with `core[:, None]` and `core[None, :]`."]),
      part("hdbscan", "p2", "Grow the minimum spanning tree with Prim's algorithm.", ["Pick the next point with `np.where(in_tree, np.inf, best).argmin()`.", "After adding j, a point outside the tree gets a cheaper link if `M[j] < best`; remember `via = j` for those."]),
      part("hdbscan", "p3", "Cut the tree at one height: union-find on the short edges, small groups become noise.", ["Union: `parent[find(i)] = find(j)` for every edge with `w <= eps`.", "`np.unique(roots, return_inverse=True, return_counts=True)` gives each point's group and every group's size."]),
    ],
  },
  local: [localListing("hdbscan-size", "min_cluster_size on all 77 intents", ["sentence-transformers", "scikit-learn", "umap-learn", "hdbscan"])],
  checks: [
    { id: "m07-hd-cut", prompt: "The best single cut through the mutual-reachability tree reaches ARI 0.848; HDBSCAN reaches 0.910 on the same tree. Why?", options: ["HDBSCAN uses more neighbours", "Our intents differ in density, so one cut either splits the loose ones or merges the dense ones; HDBSCAN picks each cluster at the density level where it's most stable", "HDBSCAN sees the labels", "The cut uses the wrong distance"], correctIndex: 1, explanation: "Median core distance per intent ranges from 0.16 to 0.46. Excess of mass chooses clusters from different levels of the condensed tree." },
    { id: "m07-hd-size", prompt: "Every intent has 30 queries. Why does min_cluster_size 30 collapse HDBSCAN from 15+ clusters to 7?", options: ["30 is too slow to compute", "A cluster for one intent would need all 30 of its queries; once any is lost to a neighbour the rest is too small, so intents only survive merged into broad groups", "min_cluster_size must be even", "UMAP was fitted with 15 neighbours"], correctIndex: 1, explanation: "min_cluster_size must be clearly smaller than the smallest topic you want to find. On 77 intents of 40, ARI peaks at size 20 and halves at 40." },
    { id: "m07-hd-noise", prompt: "After UMAP, \"WHAT IS THE SOLUTION OF THIS PROBLEM\" sits inside the exchange_rate topic instead of being noise. What should you take from this?", options: ["HDBSCAN is broken", "UMAP links every point to its nearest neighbour, so isolated documents get pulled into the nearest clump; detect off-topic documents in the original embedding space", "The query really is about exchange rates", "Lower min_cluster_size until it becomes noise"], correctIndex: 1, explanation: "On the raw vectors it's the least typical query (GLOSH 0.535) and is noise. After UMAP its core distance is ordinary, so HDBSCAN has no reason to leave it out." },
  ],
  oneSentence: "HDBSCAN turns distances into mutual reachability, builds a minimum spanning tree, and picks the most stable clusters from every level of it; keep min_cluster_size well below your smallest topic, and remember that after UMAP its noise marks documents between topics, not off-topic ones.",
  deeper: [
    { label: "hdbscan documentation, How HDBSCAN Works", url: "https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html", adds: "Pictures of each step: core distances, the spanning tree, the condensed tree and cluster selection." },
    { label: "hdbscan documentation, Parameter Selection for HDBSCAN", url: "https://hdbscan.readthedocs.io/en/latest/parameter_selection.html", adds: "min_cluster_size, min_samples, cluster_selection_epsilon and leaf vs EOM, with examples." },
    { label: "scikit-learn, HDBSCAN user guide", url: "https://scikit-learn.org/stable/modules/clustering.html#hdbscan", adds: "scikit-learn's implementation, how its min_samples counts the point itself, and its relation to DBSCAN." },
  ],
};
