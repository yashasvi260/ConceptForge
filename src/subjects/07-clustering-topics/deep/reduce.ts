import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const reduce: DeepLesson = {
  why: [
    "BERTopic doesn't cluster the embeddings it computes. It first squeezes the 384 numbers per document down to 5 with UMAP, and only then runs HDBSCAN. That step costs time, adds a random seed and throws information away, so it needs a reason.",
    "The usual reason is the \"curse of dimensionality\": in many dimensions, the nearest and the farthest point end up at similar distances, so \"near\" stops meaning much. That's true for random points, but our queries aren't random. This lesson measures how much it applies to them, and finds a more precise reason. HDBSCAN looks for regions where points are packed much closer together than elsewhere. On the raw 384-D vectors, a query's 10th nearest neighbour is still 61% as far away as a typical other query. There are no tight regions to find, and HDBSCAN calls a quarter of the queries noise.",
    "You'll compare two ways to reduce. **PCA** keeps the directions with the most variance. **UMAP** keeps neighbourhoods and packs them tight. You'll also see that k-means, which needs no density, did well without any reduction.",
  ],
  worked: [
    { kind: "text", text: "First, how much distances bunch up. Each uniform row is 540 random points in d dimensions; the last row is our queries. Contrast is (farthest − nearest) / nearest, averaged over 200 points; the last column is the distance to the 10th nearest other point divided by the median distance between pairs:" },
    {
      kind: "table",
      caption: "Distances bunch up as dimensions grow: 540 uniform random points in d dimensions, and our queries",
      columns: ["points", "dimensions", "contrast", "10th neighbour / median"],
      rows: [
        ["uniform random", 2, 74.07, 0.157],
        ["uniform random", 5, 6.664, 0.424],
        ["uniform random", 10, 2.514, 0.599],
        ["uniform random", 20, 1.271, 0.724],
        ["uniform random", 50, 0.636, 0.832],
        ["uniform random", 100, 0.408, 0.881],
        ["uniform random", 384, 0.183, 0.941],
        ["our 540 queries (MiniLM)", 384, 2.42, 0.607],
      ],
      source: "worked/reduce.py",
    },
    { kind: "text", text: "Our 384-D queries behave like random points in about 10 dimensions: real embeddings are far less concentrated than their dimension suggests. Next, what each way of reducing keeps:" },
    {
      kind: "table",
      caption: "What each reduction keeps of a query's neighbourhood (10 nearest neighbours)",
      columns: ["space", "variance kept", "neighbours kept", "same-intent neighbours", "10th neighbour / median"],
      rows: [
        ["384-D (no reduction)", "—", 1, 0.937, 0.607],
        ["PCA 2", "18.6%", 0.293, 0.512, 0.128],
        ["PCA 3", "24.9%", 0.424, 0.695, 0.174],
        ["PCA 5", "36.4%", 0.548, 0.832, 0.213],
        ["PCA 10", "53.0%", 0.644, 0.916, 0.28],
        ["PCA 20", "68.9%", 0.744, 0.94, 0.378],
        ["PCA 30", "76.5%", 0.798, 0.937, 0.449],
        ["PCA 50", "85.2%", 0.873, 0.939, 0.519],
        ["PCA 100", "94.4%", 0.95, 0.937, 0.576],
        ["UMAP 2", "—", 0.627, 0.954, 0.013],
        ["UMAP 5", "—", 0.635, 0.947, 0.015],
        ["UMAP 10", "—", 0.653, 0.952, 0.018],
      ],
      source: "worked/reduce.py",
    },
    { kind: "text", text: "UMAP keeps fewer exact neighbours than PCA 20, but more of the ones that share the intent, and it pulls each neighbourhood in tight. What the two clusterers make of each space:" },
    {
      kind: "table",
      caption: "What the clusterers make of each space (HDBSCAN min_cluster_size 10; k-means k = 18)",
      columns: ["space", "HDBSCAN clusters", "noise", "HDBSCAN ARI", "k-means ARI"],
      rows: [
        ["384-D (no reduction)", 13, "25.7%", 0.304, 0.877],
        ["PCA 2", 8, "26.7%", 0.173, 0.39],
        ["PCA 3", 5, "9.3%", 0.081, 0.536],
        ["PCA 5", 11, "22.6%", 0.326, 0.643],
        ["PCA 10", 14, "14.6%", 0.541, 0.851],
        ["PCA 20", 16, "17.0%", 0.598, 0.906],
        ["PCA 30", 15, "19.3%", 0.529, 0.86],
        ["PCA 50", 15, "25.6%", 0.406, 0.836],
        ["PCA 100", 15, "27.6%", 0.363, 0.841],
        ["UMAP 2", 18, "0.9%", 0.908, 0.921],
        ["UMAP 5", 18, "0.9%", 0.91, 0.919],
        ["UMAP 10", 17, "0.2%", 0.878, 0.921],
      ],
      source: "worked/reduce.py",
    },
  ],
  concept: [
    {
      heading: "Near and far in many dimensions",
      paragraphs: [
        "Take random points in a cube and pick one. In 2 dimensions its nearest neighbour may be almost on top of it while the farthest is across the cube: in our table the farthest is on average about 75 times as far away as the nearest. Add dimensions and every distance becomes a sum of more and more independent squared differences, which all tend to the same total. In 384 dimensions the farthest point is only 18% farther than the nearest. Beyer et al. (1999) proved this happens for a wide range of data distributions, and asked when nearest-neighbour search still means anything.",
        "Our queries are not random points, though. Their contrast is 2.42 and their 10th neighbour sits at 0.607 of the median distance, which is how uniform random points behave in about 10 dimensions, not 384. An embedding model puts texts on a much lower-dimensional surface inside its 384 dimensions, because most combinations of numbers never occur for real sentences. That's why nearest neighbours were meaningful in lesson 2: 93.7% of each query's 10 nearest neighbours share its intent.",
        "Some bunching remains. The middle 80% of all pairs have cosine similarities between 0.006 and 0.41, which are distances between 1.09 and 1.41 on unit vectors. Lesson 3 met the result: the D² weights of plain k-means++ were nearly uniform.",
      ],
      formula: {
        expr: "contrast = (d_max − d_min) / d_min    core ratio = mean(d_10) / median(all pairwise distances)",
        symbols: [
          { sym: "d_min, d_max", meaning: "a point's distance to its nearest and farthest other point" },
          { sym: "d_10", meaning: "distance to the 10th nearest other point: HDBSCAN's core distance with min_samples = 10" },
        ],
        example: "Points at 0, 1 and 3: contrasts (3 − 1)/1 = 2, (2 − 1)/1 = 1, (3 − 2)/2 = 0.5; mean 1.167.",
      },
      mistake: "Assuming that a 384-D embedding suffers the full curse of dimensionality, or none of it. Measure your own data: our queries behave like 10-D random points, so nearest neighbours work, but density is still flat.",
      lab: { view: "reduce-curse", label: "Near and far", task: "Start with uniform points in 2-D and raise the dimensions to 384. Watch the histogram narrow and the yellow 10th-neighbour bar move right. Then switch to our queries: which dimension do they resemble?" },
    },
    {
      heading: "PCA: keep the directions of most variance",
      paragraphs: [
        "**Principal component analysis** finds the directions along which the data varies most. Centre the data (subtract the mean), take its singular value decomposition Xc = U S Vᵀ, and the rows of Vᵀ are the directions, in order. The share of variance along direction j is s_j² / Σ s². To reduce to k dimensions, project onto the first k: Z = Xc · V_k. It's a rotation followed by dropping coordinates, so it's fast, has no random seed, and maps new documents with one matrix product.",
        "On our queries the variance is spread out. The first component holds 9.9%, five hold 36.4%, and 80% takes 37 components. No small set of straight directions describes these sentences, so a 5-D PCA keeps only 55% of each query's 10 nearest neighbours, and only 83% of its neighbours still share its intent.",
        "PCA can only rotate and drop. It never brings a neighbourhood closer together. At 20 components it keeps 74% of the neighbours and the same-intent rate is back to 94%, but the 10th neighbour is still at 0.38 of the median distance. HDBSCAN's best result on any PCA space is ARI 0.598 with 17% noise.",
      ],
      formula: {
        expr: "Xc = X − mean(X) = U S Vᵀ    Z = Xc V_k    share_j = s_j² / Σ_i s_i²",
        symbols: [
          { sym: "V_k", meaning: "the first k rows of Vᵀ, as columns: the k directions of most variance" },
          { sym: "s_j", meaning: "j-th singular value; s_j² / n is the variance along direction j" },
        ],
        example: "200 points along the line y = 2x with a little noise: the first component holds 99.95% of the variance.",
      },
      mistake: "Choosing PCA's k by variance kept. Keeping 95% of our queries' variance takes 107 components, barely a reduction, and variance isn't what clustering needs: PCA 100 keeps 95% of the neighbours but leaves the 10th one at 0.58 of the median, and HDBSCAN still calls 28% of the queries noise.",
      lab: { view: "reduce-spaces", label: "Reduce, then cluster", task: "Step through PCA 2 to PCA 100. Which keeps the most neighbours, which gives the best HDBSCAN, and which the best k-means? Are they the same?" },
    },
    {
      heading: "Why HDBSCAN needs UMAP and k-means doesn't",
      paragraphs: [
        "HDBSCAN (lesson 6) builds clusters from regions where points sit much closer together than the points around them. With BERTopic's defaults, a point's density is measured by its core distance: the distance to its 10th nearest other point. On the raw vectors the core distance is 61% of a typical distance, so dense regions barely stand out. HDBSCAN keeps 13 clusters and calls 25.7% of the queries noise (ARI 0.304).",
        "**UMAP** (lesson 5) builds a graph linking each point to its nearest neighbours, then lays the graph out in a few dimensions. With min_dist 0 it packs neighbours as close as it can. In UMAP 5-D, the 10th neighbour is at 0.015 of the median distance: each intent becomes a tight clump with empty space around it. HDBSCAN now finds 18 clusters, with 0.9% noise and ARI 0.910. That run used UMAP seed 42, a lucky one: over seeds 0–4 the same setting averages 0.863 (lesson 5). It is still far above any PCA row, none of which depends on a seed.",
        "UMAP keeps only 63.5% of the exact 10 nearest neighbours, fewer than PCA 20 does. It keeps the ones that matter: 94.7% of its neighbours share the query's intent, more than in 384-D. k-means needs no density. Assigning a point to its nearest centre works on the raw vectors (ARI 0.877), and UMAP raises that only to 0.919.",
      ],
      mistake: "Running HDBSCAN on raw embeddings, getting mostly noise, and lowering min_cluster_size until the noise goes away. The problem is the space, not the parameter: reduce with UMAP first, or use k-means if every document must be assigned anyway.",
      lab: { view: "reduce-neighbours", label: "One query's neighbourhood", task: "Pick a few queries. Compare the 10th neighbour's relative distance in 384-D and in UMAP 5-D, and count the ✓ marks in each. Find a query where UMAP swaps in a neighbour with a different intent." },
    },
    {
      heading: "What reducing costs",
      paragraphs: [
        "UMAP's space is built for finding clusters, not for measuring. The UMAP documentation warns that it doesn't preserve density and can tear one cluster into pieces that weren't separate in the data. The sizes of clumps and the gaps between them mean little. So keep the original 384-D vectors for everything else: similarity search, a topic's centre, nearest-neighbour checks. BERTopic does the same split. It clusters on a 5-D UMAP and draws its document map from a separate 2-D UMAP fit.",
        "How many dimensions to keep? With seed 42, HDBSCAN scores 0.908 on UMAP 2, 0.910 on UMAP 5 and 0.878 on UMAP 10. Over seeds 0–4 the order changes: 2 dimensions average 0.891, 5 average 0.863 and 10 average 0.856, and the ranges overlap, so one seed can't rank them. BERTopic's default is 5, and the UMAP documentation suggests trying around 10 when the goal is clustering. Lesson 5 sweeps this along with n_neighbors and min_dist, over several seeds.",
      ],
      mistake: "Reading a UMAP plot's distances or cluster sizes as facts about the documents: \"these two topics are far apart\", \"this topic is twice as big\". The map keeps who is near whom, roughly. It doesn't keep how far, or how dense.",
      lab: { view: "reduce-spaces", label: "Reduce, then cluster", task: "Compare UMAP 2, 5 and 10 with the 384-D row. How much does the number of UMAP dimensions matter here, compared with whether you use UMAP at all?" },
    },
  ],
  guided: "Before opening **Near and far**, predict which uniform dimension our 384-D queries will look like: 384, 100 or about 10? Then, before **Reduce, then cluster**, predict whether PCA to 50 dimensions or UMAP to 5 gives HDBSCAN the better clusters, and why.",
  build: {
    id: "m07-reduce",
    title: "Measure distance concentration and write PCA",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("reduce", "p1", "Measure how distances bunch up: relative contrast, and the 10th neighbour's distance over the median distance.", ["`np.delete(D[i], i)` drops a point's zero distance to itself.", "After `np.sort(D, axis=1)`, column 0 is the point itself, so column k is its k-th nearest OTHER point; `np.triu_indices(n, 1)` lists each pair once."]),
      part("reduce", "p2", "Write PCA with the SVD: centre, decompose, project, and report each component's share of the variance.", ["Centre first: `Xc = X - X.mean(axis=0)`. Without it the first direction just points at the mean.", "Variance shares use the SQUARED singular values; the directions are the ROWS of `Vt`, so project with `Xc @ Vt[:k].T`."]),
      part("reduce", "p3", "Score a reduced space: the share of each point's 10 nearest neighbours it keeps.", ["`np.fill_diagonal(D, np.inf)` stops a point being its own nearest neighbour.", "Compare the two neighbour lists row by row with `len(set(p) & set(q)) / k` and average."]),
    ],
  },
  local: [localListing("reduce-spaces", "Reduce, then cluster, on all 77 intents", ["sentence-transformers", "scikit-learn", "umap-learn", "hdbscan"])],
  checks: [
    { id: "m07-red-curse", prompt: "Our queries' 10th nearest neighbour is at 0.607 of the median pairwise distance; for uniform random points in 384-D it's 0.941. What does that tell you?", options: ["Our embeddings are broken", "Real embeddings lie on a much lower-dimensional surface, so they behave like random points in about 10-D: neighbours are meaningful, but density is still flat", "384 dimensions is too few", "Distances can't be compared in high dimensions at all"], correctIndex: 1, explanation: "Nearest neighbours work (93.7% share the intent), but the 10th neighbour is still 61% as far as a typical point, which is too flat for density clustering." },
    { id: "m07-red-pca", prompt: "PCA to 100 dimensions keeps 94% of the variance and 95% of each query's neighbours, yet HDBSCAN calls 28% of queries noise. Why?", options: ["PCA lost the important 6%", "PCA only rotates and drops directions; it never packs neighbourhoods tighter, so dense regions still don't stand out", "100 dimensions is too many for HDBSCAN to run", "PCA needs a random seed"], correctIndex: 1, explanation: "The 10th neighbour stays at 0.58 of the median distance. UMAP with min_dist 0 brings it to 0.015, and HDBSCAN then finds 18 clusters with 0.9% noise." },
    { id: "m07-red-use", prompt: "After clustering on a 5-D UMAP, you want to find documents similar to a new one. Which vectors should you search?", options: ["The 5-D UMAP coordinates: they're smaller", "The 2-D map, since it's what people look at", "The original 384-D embeddings: UMAP is tuned for clusters and doesn't keep distances or density", "Either; they hold the same information"], correctIndex: 2, explanation: "UMAP keeps only 63.5% of the exact neighbours and distorts distances. Keep the original embeddings for search and similarity; use the reduced space only to cluster." },
  ],
  oneSentence: "Our 384-D embeddings behave like 10-D random points, so neighbours are meaningful but density is flat: PCA keeps variance and can't fix that, UMAP packs neighbourhoods tight so HDBSCAN can find them, and k-means barely needs either.",
  deeper: [
    { label: "UMAP documentation, Using UMAP for Clustering", url: "https://umap-learn.readthedocs.io/en/latest/clustering.html", adds: "HDBSCAN on raw and PCA-reduced data vs on UMAP, parameter advice for clustering, and the caveats about density and false tears." },
    { label: "scikit-learn, PCA user guide", url: "https://scikit-learn.org/stable/modules/decomposition.html#pca", adds: "PCA by SVD, explained variance, whitening, and randomized and incremental PCA for large data." },
  ],
};
