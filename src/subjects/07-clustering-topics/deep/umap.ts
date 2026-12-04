import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const umap: DeepLesson = {
  why: [
    "Lesson 4 showed that UMAP turns flat 384-D vectors into tight clumps that HDBSCAN can find, lifting ARI from 0.304 to 0.910. That made UMAP look like a fixed preprocessing step, but it has settings and a random seed, and both move the result.",
    "UMAP is also the least understood part of the pipeline. People read its 2-D maps as if they were pictures of the data, tune it until the plot looks clean, and compare settings using a single run. This lesson opens it up. You'll build the weighted neighbour graph it starts from and see how its layout turns that graph into clumps. Then you'll measure what its settings and seeds do to the clusters.",
    "The measurements bring some surprises. The default settings' recorded score of 0.910 came from a lucky seed: five other seeds give 0.834 to 0.878. The setting that best preserves neighbours clusters worst. And the score most often used to check an embedding, trustworthiness, barely changes across settings that cluster very differently.",
  ],
  worked: [
    { kind: "text", text: "UMAP starts from a graph. Here is one query's row of it with BERTopic's n_neighbors = 15: its 14 nearest other queries by cosine distance, the weight it gives each (→), the weight each gives it back (←, 0 when the query isn't on their list), and their fuzzy union:" },
    {
      kind: "table",
      caption: "Inside the graph: \"Do I need my phone to use the app?\" (lost_phone) and its 14 nearest neighbours",
      columns: ["#", "intent", "cosine distance", "weight →", "weight ←", "union", "query"],
      rows: [
        [1, "lost_phone", 0.444, 1, 1, 1, "Can I use your services without access to the app?"],
        [2, "forgot_passcode", 0.479, 0.573, 0, 0.573, "I don't have my passcode to access the app."],
        [3, "lost_phone", 0.49, 0.483, 0, 0.483, "My phone was left at a hotel and I can't access the app."],
        [4, "lost_phone", 0.51, 0.352, 0, 0.352, "My things were stolen and I need to know if I can still use this app."],
        [5, "lost_phone", 0.537, 0.231, 0.092, 0.302, "What do I do if I can't access the app?"],
        [6, "forgot_passcode", 0.54, 0.219, 0, 0.219, "I forgot the passcode on my app."],
        [7, "mobile_wallet", 0.542, 0.213, 0.2, 0.371, "Can I use google play as my primary app to Top up?"],
        [8, "lost_phone", 0.545, 0.201, 0, 0.201, "I lost my phone. What do I need to do?"],
        [9, "lost_phone", 0.577, 0.122, 0, 0.122, "What should I do if I lost my phone?"],
        [10, "lost_phone", 0.58, 0.116, 0, 0.116, "If I lost my phone, how can I stop someone from accessing my account through the app?"],
        [11, "lost_phone", 0.582, 0.113, 0, 0.113, "What do I do if I lost my phone?"],
        [12, "lost_phone", 0.582, 0.113, 0, 0.113, "Everything I have was stolen yesterday making it so I don't have access to the app, what should I do?"],
        [13, "lost_phone", 0.592, 0.097, 0.197, 0.275, "Is it possible to access my phone from the hotel/"],
        [14, "lost_phone", 0.608, 0.075, 0, 0.075, "my phone was lost"],
      ],
      source: "worked/umap.py",
    },
    { kind: "text", text: "Next, what the settings do. Each row was run with seed 42 (the recorded grid) and again with seeds 0 to 4; HDBSCAN uses BERTopic's min_cluster_size 10:" },
    {
      kind: "table",
      caption: "UMAP settings scored by HDBSCAN: seed 42 alone, and five other seeds (0–4)",
      columns: ["n_neighbors", "min_dist", "dimensions", "trustworthiness", "clusters", "noise", "ARI, seed 42", "ARI, mean of 5", "ARI range"],
      rows: [
        [5, 0, 5, 0.9856, "16–19", "3.9%", 0.809, 0.822, "0.788–0.842"],
        [15, 0, 5, 0.9896, "16–17", "0.9%", 0.91, 0.863, "0.834–0.878"],
        [30, 0, 5, 0.9903, "16–17", "1.3%", 0.869, 0.868, "0.858–0.877"],
        [50, 0, 5, 0.9903, "15–16", "1.8%", 0.838, 0.818, "0.791–0.846"],
        [15, 0.1, 5, 0.9907, "16–17", "0.7%", 0.873, 0.841, "0.823–0.875"],
        [15, 0.5, 5, 0.9929, "11–15", "1.0%", 0.795, 0.623, "0.535–0.758"],
        [15, 0, 2, 0.9891, "18–19", "1.3%", 0.908, 0.891, "0.859–0.909"],
        [15, 0, 10, 0.9905, "16–17", "0.4%", 0.878, 0.856, "0.831–0.873"],
      ],
      source: "worked/umap.py",
    },
    { kind: "text", text: "Finally, what min_dist changes: the curve that turns a distance in the layout into a similarity, with the a and b umap-learn fits for each value:" },
    {
      kind: "table",
      caption: "What min_dist sets: similarity 1 / (1 + a·d^2b) between two points d apart in the layout",
      columns: ["min_dist", "a", "b", "d = 0.1", "d = 0.5", "d = 1", "d = 2"],
      rows: [
        [0, 1.9328, 0.7905, 0.952, 0.608, 0.341, 0.147],
        [0.1, 1.5769, 0.8951, 0.975, 0.687, 0.388, 0.155],
        [0.5, 0.583, 1.3342, 0.999, 0.916, 0.632, 0.212],
      ],
      source: "worked/umap.py",
    },
  ],
  concept: [
    {
      heading: "From neighbours to a weighted graph",
      paragraphs: [
        "UMAP (McInnes, Healy and Melville 2018) begins by finding each point's n_neighbors nearest points, counting itself. umap-learn computes them exactly below 4,096 points and approximately above. Each point then gives its neighbours weights in two steps. First, **ρ** is the distance to its nearest other point, and that neighbour gets weight 1, so no point is left unconnected. Second, the others get exp(−(d − ρ)/σ), with **σ** found by binary search so that the weights add up to log₂(n_neighbors).",
        "That second rule is the important one. A point in a dense region, with neighbours close by, gets a small σ. A point in a sparse region gets a large one. Either way its neighbourhood carries the same total weight. UMAP treats every neighbourhood as equally full, which is why it can't preserve density, and why it makes clumps out of groups that were only slightly closer together than the rest.",
        "The weights are directed. Query 13 in the table puts \"my phone was lost\" on its list, but that query's own 14 nearest don't include query 13. UMAP combines the two directions with a fuzzy union, a + b − ab: the probability that at least one of two independent edges exists. Ten of query 13's 14 edges run one way only, and the union keeps all of them.",
      ],
      formula: {
        expr: "w(i→j) = exp(−max(0, d_ij − ρ_i) / σ_i)    Σ_j w(i→j) = log₂ k    w_ij = w(i→j) + w(j→i) − w(i→j)·w(j→i)",
        symbols: [
          { sym: "ρ_i", meaning: "distance from i to its nearest other point" },
          { sym: "σ_i", meaning: "i's own scale, found by binary search" },
          { sym: "k", meaning: "n_neighbors, counting the point itself" },
        ],
        example: "Distances 0 (itself), 1, 2, 3 with k = 4: ρ = 1, and 1 + e^(−1/σ) + e^(−2/σ) = 2 gives σ = 2.078.",
      },
      lab: { view: "umap-graph", label: "One row of the graph", task: "Look at query 13 with n_neighbors 15, then 5 and 50. How do ρ, σ and the number of one-way edges change? Find a query whose list includes several other intents: how big are their weights?" },
    },
    {
      heading: "Laying out the graph",
      paragraphs: [
        "Next, UMAP places the points in the chosen number of dimensions. It starts from a spectral layout of the graph, then nudges points for a fixed number of epochs (500 below 10,000 points). Points joined by an edge pull together, in proportion to the edge's weight. Randomly drawn pairs push apart, 5 per edge sampled (negative sampling). The loss being minimised is the cross-entropy between the graph's weights and the similarities in the layout.",
        "A similarity in the layout is 1 / (1 + a·d^2b), and **min_dist** sets a and b. With min_dist 0, two points 0.1 apart have similarity 0.952, and 0.5 apart only 0.608, so the attraction keeps pulling neighbours until they nearly coincide. With min_dist 0.5, points 0.5 apart already count as 0.916 similar, so the pull stops early and groups stay loose. That's the difference between tight clumps HDBSCAN can find and a smooth map that looks good: a mean ARI of 0.863 against 0.623.",
        "Nothing in the layout is a measured distance. Clump sizes come from the equal-weight rule, and the gaps between clumps come from the repulsion.",
      ],
      formula: {
        expr: "loss = Σ_pairs [ w log(w / q) + (1 − w) log((1 − w) / (1 − q)) ]",
        symbols: [
          { sym: "w", meaning: "the pair's weight in the graph (0 for most pairs, which is what repulsion pushes towards)" },
          { sym: "q", meaning: "similarity of the two points in the layout, d apart: 1 / (1 + a·d^2b)" },
          { sym: "a, b", meaning: "fitted so q drops off just after min_dist (min_dist 0: a = 1.933, b = 0.790)" },
        ],
        example: "min_dist 0.5, d = 1: q = 1 / (1 + 0.583 × 1^2.668) = 0.632.",
      },
      lab: { view: "umap-map", label: "Your own UMAP map", task: "Run with min_dist 0, then 0.5, same seed. Colour by intent and by cluster. Which map looks nicer, and which gives HDBSCAN more clusters that match the intents?" },
    },
    {
      heading: "Choosing the settings",
      paragraphs: [
        "**n_neighbors** sets how far each point looks. At 5, the graph sees only very local structure: HDBSCAN finds 16 to 19 clusters with 3.9% noise, and mean ARI drops to 0.822. At 50, neighbourhoods reach into other intents and merge them, giving 15 to 16 clusters and mean ARI 0.818. On our 540 queries, 15 and 30 work best (0.863 and 0.868). The right value grows with the size of the groups you want to find, and the UMAP documentation suggests 30 for clustering.",
        "**n_components** mattered least. Mean ARI is 0.891 in 2 dimensions, 0.863 in 5 and 0.856 in 10. BERTopic's default of 5 is a safe middle; on a larger corpus with more topics, more dimensions may help.",
        "**Trustworthiness** (Venna and Kaski 2001) is the usual check that a reduction kept neighbours. For each point, it counts the neighbours in the reduced space that weren't neighbours originally, weighted by how far down the original ranking they were. It scores 1 when every new neighbour was an old one, and about 0.5 for random points. Across all 36 recorded settings it stays between 0.984 and 0.993, and the highest value goes with min_dist 0.5, the worst setting for clustering. It measures whether the map is faithful, and a faithful map isn't the same as a clusterable one.",
      ],
      formula: {
        expr: "T(k) = 1 − 2 / (n k (2n − 3k − 1)) · Σ_i Σ_{j ∈ U_k(i)} (r(i, j) − k)",
        symbols: [
          { sym: "U_k(i)", meaning: "points among i's k nearest in the reduced space but not in the original" },
          { sym: "r(i, j)", meaning: "j's rank among i's neighbours in the original space" },
        ],
        example: "UMAP 5-D: 0.990; random 5-D points: 0.507.",
      },
      mistake: "Tuning UMAP by trustworthiness, or by how clean the 2-D plot looks. Both reward a faithful map. min_dist 0.5 has the highest trustworthiness and the worst clusters. Score the clusters you get, against labels if you have a sample or by reading them if you don't.",
      lab: { view: "umap-settings", label: "Settings, scored two ways", task: "Move min_dist from 0 to 0.5 at n_neighbors 15 and 5 dimensions. Which way does trustworthiness move, and which way does ARI move?" },
    },
    {
      heading: "Seeds and reproducibility",
      paragraphs: [
        "UMAP is random: the edges it samples, the negative samples and the order of its updates all depend on the seed. With BERTopic's settings, seed 42 gave ARI 0.910 and seeds 0 to 4 gave 0.834 to 0.878. The spread from seeds alone is as large as the difference between n_neighbors 15 and 50. Every earlier lesson that quoted 0.910 was quoting a lucky run, and this is why lesson 9 reports a mean over seeds.",
        "BERTopic's default UMAP sets no random_state, so two fits of the same model on the same documents give different topics. Passing your own `UMAP(..., random_state=42)` fixes it, but umap-learn then runs on a single thread, since its classic layout's parallel updates aren't reproducible. It warns about this. Version 0.6 also warns that a future release will change the default layout (new initialisation, Adam optimiser) and produce different embeddings. Set `compatibility_layout` explicitly and pin the version if you need results to stay the same.",
      ],
      mistake: "Comparing two settings with one run each. A difference smaller than the seed spread (about 0.04 ARI here) isn't a difference. Run each setting over a few seeds and compare means and ranges.",
      lab: { view: "umap-map", label: "Your own UMAP map", task: "Keep n_neighbors 15 and min_dist 0 and run seeds 0 to 4. How much do the cluster count and ARI move with nothing but the seed changed?" },
    },
  ],
  guided: "Before opening **Settings, scored two ways**, predict which min_dist (0, 0.1 or 0.5) gives the highest trustworthiness and which gives the best clusters. Then, in **Your own UMAP map**, predict how much ARI moves when only the seed changes.",
  build: {
    id: "m07-umap",
    title: "Build UMAP's graph and score a reduction",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("umap", "p1", "Find each query's ρ and σ: the nearest-neighbour distance, and the scale that makes its weights add up to log₂ k.", ["Column 0 of each row is the point itself; use `row[1:]` for the others, and the smallest non-zero distance for ρ.", "Too much weight means σ is too big: set `hi = s` and halve towards `lo`; otherwise raise `lo`, doubling while `hi` is still infinite."]),
      part("umap", "p2", "Turn the neighbour lists into UMAP's symmetric graph: directed weights, then the fuzzy union.", ["Skip column 0 (the point itself); the nearest neighbour gets exp(0) = 1 because d − ρ = 0.", "The union is `W + W.T - W * W.T`, not `W + W.T`: weights are probabilities and must stay at most 1."]),
      part("umap", "p3", "Write trustworthiness: penalise each new neighbour by how far it ranked in the original space.", ["Add infinity on the diagonal (or use `np.fill_diagonal`) so a point isn't its own neighbour in Z.", "`Rx[np.arange(n)[:, None], nz]` gives the original ranks of each point's new neighbours; add up `max(0, rank − k)`."]),
    ],
  },
  local: [localListing("umap-sweep", "UMAP settings over three seeds on all 77 intents", ["sentence-transformers", "scikit-learn", "umap-learn", "hdbscan"])],
  checks: [
    { id: "m07-um-sigma", prompt: "Why does UMAP give every point its own σ, chosen so its neighbour weights add up to log₂ k?", options: ["To make the layout faster", "So every neighbourhood carries the same total weight, whether its points are close together or spread out; this is also why UMAP doesn't preserve density", "To normalise the vectors", "Because cosine distance needs it"], correctIndex: 1, explanation: "A point in a dense region gets a small σ, one in a sparse region a large σ, and both end up with the same total weight. Groups that were only slightly denser than their surroundings become tight clumps." },
    { id: "m07-um-trust", prompt: "min_dist 0.5 gives the highest trustworthiness of all 36 settings (0.993), but mean ARI 0.623 against 0.863 for min_dist 0. What does this tell you?", options: ["Trustworthiness is computed wrongly", "A faithful map of neighbours isn't the same as a clusterable one: min_dist 0.5 keeps groups loose, so density clustering finds fewer, mixed clusters", "ARI is unreliable", "min_dist only affects the 2-D picture"], correctIndex: 1, explanation: "Trustworthiness stays within 0.984–0.993 across all settings. To tune UMAP for clustering, score the clusters." },
    { id: "m07-um-seed", prompt: "Setting A scores ARI 0.878 and setting B 0.860, each from one UMAP run. What can you conclude?", options: ["A is better", "B is better", "Nothing yet: seeds alone move ARI by about 0.04 here, so run each setting over several seeds and compare the means", "UMAP is broken"], correctIndex: 2, explanation: "With BERTopic's defaults, seeds 0–4 gave 0.834 to 0.878, and seed 42 gave 0.910." },
  ],
  oneSentence: "UMAP links each point to its nearest neighbours with weights that make every neighbourhood equally full, then lays the graph out so linked points pull together; min_dist 0 gives the tight clumps HDBSCAN needs, trustworthiness can't tell you which settings cluster well, and the seed alone moves the result as much as the settings do.",
  deeper: [
    { label: "McInnes, Healy & Melville 2018, UMAP", url: "https://arxiv.org/abs/1802.03426", adds: "The theory behind the graph (fuzzy simplicial sets), the cross-entropy layout, and comparisons with t-SNE." },
    { label: "UMAP documentation, How UMAP Works", url: "https://umap-learn.readthedocs.io/en/latest/how_umap_works.html", adds: "An illustrated walk through the local distances, the fuzzy union and the layout." },
    { label: "UMAP documentation, Basic UMAP Parameters", url: "https://umap-learn.readthedocs.io/en/latest/parameters.html", adds: "Pictures of what n_neighbors, min_dist, n_components and the metric do on a small dataset." },
  ],
};
