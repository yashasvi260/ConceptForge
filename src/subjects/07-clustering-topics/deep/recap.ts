import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const recap: DeepLesson = {
  why: [
    "You've now built every block of BERTopic: embed, reduce with UMAP, cluster with HDBSCAN, describe with c-TF-IDF, and optionally name with an LLM. BERTopic is these blocks in a row, and each one is a constructor argument you can replace: `embedding_model`, `umap_model`, `hdbscan_model`, `vectorizer_model`, `ctfidf_model` and `representation_model`. This lesson puts them together and measures what each choice is worth.",
    "One run doesn't tell you. Our default run (UMAP seed 42) scored ARI 0.910 and placed 92.2% of the held-back queries in a topic of their own intent; over seeds 0 to 4 the same pipeline averages 0.863 and 86.8%. So every swap here is run over five seeds and compared with the defaults run by run. Only one swap wins on every seed: changing the embedder to bge-small, which lesson 2 found clusters our queries better, lifts ARI to 0.931.",
    "Two practical questions finish the module. What do you do with the documents HDBSCAN left out, and how do you place documents that arrive after fitting? You'll build both answers from the stored vectors and check them against BERTopic.",
  ],
  worked: [
    { kind: "text", text: "First, one block at a time. Each row changes one block of the default pipeline and runs it with UMAP seeds 0–4 (for PCA and k-means the seed goes to them). The last column compares every run with every run of the defaults:" },
    {
      kind: "table",
      caption: "Swap one block at a time, five seeds each (ARI against the hidden intents)",
      columns: ["pipeline", "ARI, mean", "ARI, range", "topics", "noise", "held-back matched", "against the defaults"],
      rows: [
        ["BERTopic's defaults: MiniLM → UMAP → HDBSCAN", 0.8627, "0.834–0.8785", 16.8, "0.9%", "86.8%", "—"],
        ["embedder: bge-small-en-v1.5", 0.931, "0.9286–0.9332", 18, "0.1%", "94.8%", "better"],
        ["embedder: all-mpnet-base-v2", 0.8274, "0.8056–0.8561", 16.2, "0.9%", "79.3%", "overlap"],
        ["reduction: PCA to 5 dimensions", 0.3255, "0.3223–0.3263", 11, "22.6%", "43.9%", "worse"],
        ["reduction: none", 0.304, "0.304–0.304", 13, "25.7%", "52.2%", "worse"],
        ["clustering: k-means, k = 18", 0.8968, "0.8629–0.9234", 18, "0.0%", "91.2%", "overlap"],
      ],
      source: "worked/recap.py",
    },
    { kind: "text", text: "Next, the outliers. BERTopic's `reduce_outliers` moves noise documents into topics after fitting. Here it is on the default run (5 noise queries) and on a leaf run that left 19.4% as noise:" },
    {
      kind: "table",
      caption: "Reassigning outliers with reduce_outliers (ARI after each strategy)",
      columns: ["run", "noise before", "ARI before", "after c-tf-idf", "after embeddings", "after distributions"],
      rows: [
        ["default (EOM, min_cluster_size 10)", "0.9%", 0.9101, 0.9195, 0.9157, 0.916],
        ["leaf, min_cluster_size 5", "19.4%", 0.355, 0.5768, 0.6113, 0.5814],
      ],
      source: "worked/recap.py",
    },
    { kind: "text", text: "Finally, the 180 held-back queries, 10 per intent, which the model never saw. BERTopic's `transform` sends them through the fitted UMAP and HDBSCAN; the shortcut compares them with each topic's mean embedding:" },
    {
      kind: "table",
      caption: "The 180 held-back queries: share placed in a topic of their own intent",
      columns: ["route", "in a topic of their intent", "left as noise", "same topic as transform()"],
      rows: [
        ["transform(): UMAP, then approximate_predict", "92.2%", "1.7%", "—"],
        ["nearest topic embedding, no UMAP or HDBSCAN", "93.9%", "0.0%", "96.7%"],
      ],
      source: "worked/recap.py",
    },
  ],
  concept: [
    {
      heading: "The pipeline as blocks",
      paragraphs: [
        "Each block answers one question, and the swaps show which answers matter. The embedder decides what \"similar\" means, and it matters most: bge-small, which placed 95.1% of each query's 10 nearest neighbours in its own intent in lesson 2, gives 0.931 on every seed, with 18 topics and almost no noise. A bigger model isn't automatically better. all-mpnet-base-v2 has twice MiniLM's dimensions and scores 0.827. The listing below repeats the swap on all 77 intents: bge-small wins on every seed there too (0.502–0.545 against 0.423–0.434), although both find only 58 or 59 topics for the 77 intents.",
        "The reduction step is what makes HDBSCAN work at all. Without it, or with PCA to five dimensions, HDBSCAN finds 11 to 13 topics, calls about a quarter of the queries noise, and scores about 0.3. Lesson 4 showed why: in 384 dimensions, or after a linear projection, the density differences HDBSCAN looks for are flat. BERTopic's documentation offers both swaps, with `BaseDimensionalityReduction()` as the empty model.",
        "k-means in place of HDBSCAN reaches 0.897 and never leaves a query out, as BERTopic's documentation says. But we told it k = 18, the true number of intents, which you won't know on real data. It also forces off-topic documents into topics.",
      ],
      mistake: "Comparing blocks on one run. Seed 42 gave the defaults 0.910, above every one of seeds 0–4 (0.834–0.879). A swap tested against that single lucky run looks worse than it is, and one tested on its own lucky seed looks better.",
      lab: { view: "recap-swaps", label: "Swap one block, run five seeds", task: "Go through the six pipelines. Which swaps change the result by more than the seed does, and which only within the spread?" },
    },
    {
      heading: "Seeds: compare spreads, not single runs",
      paragraphs: [
        "UMAP's random_state is the main source of variation in this pipeline. HDBSCAN and c-TF-IDF are deterministic, so fixing the seed makes a run repeatable, not representative. Run the pipeline over a handful of seeds and report the mean and the range. Here the defaults vary by 0.045 ARI between seeds; bge-small by only 0.005. A steadier pipeline is worth something too: its topics will look the same tomorrow.",
        "A simple, strict rule for comparing two settings: call one better only if every one of its runs beats every run of the other. bge-small passes against the defaults. k-means and mpnet don't, because their ranges overlap the defaults'. Overlap doesn't prove the two are equal, only that five seeds can't tell them apart. Without UMAP there is nothing random left: all five runs score 0.304.",
      ],
      formula: {
        expr: "better(a, b) ⇔ min(a) > max(b)    mean ± sd over seeds, sd = √(Σ (x − mean)² / n)",
        symbols: [{ sym: "a, b", meaning: "one score per seed for each setting" }],
        example: "Runs 0.90 and 0.84 against 0.85 and 0.86: the first has the higher mean (0.87 > 0.855), but 0.84 < 0.85, so the ranges overlap.",
      },
      lab: { view: "recap-swaps", label: "Swap one block, run five seeds", task: "Find the swap whose mean beats the defaults but whose verdict is still \"overlap\". What would you need to be sure?" },
    },
    {
      heading: "Outliers: reassign, or keep them out",
      paragraphs: [
        "`reduce_outliers` moves noise documents into existing topics. The \"c-tf-idf\" strategy compares each document's c-TF-IDF vector with each topic's, \"embeddings\" compares its embedding with each topic's mean embedding, \"distributions\" uses approximate_distribution, and \"probabilities\" uses HDBSCAN's soft clustering. A threshold keeps documents that match nothing well as noise. Topic words don't update by themselves; BERTopic's documentation calls `update_topics(docs, topics=new_topics)` afterwards.",
        "With 5 noise queries the effect is small: ARI rises from 0.910 to 0.916–0.920. With 19.4% noise from a leaf run it rises from 0.355 to 0.58–0.61, which is still far below the default run. Reassigning repairs a little, but it doesn't fix a poor clustering. On all 77 intents, with 9.1% noise, it lifts MiniLM's runs from 0.430 to 0.514. With the default threshold of 0, nearly every noise document gets a topic, including any that are off-topic.",
      ],
      mistake: "Reassigning every outlier with threshold 0 and then treating each topic as clean. Lesson 6 showed that noise marks documents between topics, and off-topic documents can be anywhere. Keep a threshold, or flag reassigned documents so a reviewer can see them.",
      lab: { view: "recap-outliers", label: "Reassigning outliers", task: "Read where each strategy sends the default run's 5 noise queries. Which moves would an analyst agree with?" },
    },
    {
      heading: "New documents",
      paragraphs: [
        "`transform` places new documents without refitting: embed, apply the fitted UMAP, then HDBSCAN's approximate_predict. It placed 92.2% of our held-back queries in a topic of their own intent and left 1.7% as noise. Over seeds 0–4 the same route averages 86.8%, and 94.8% with bge-small.",
        "A much simpler route works just as well here: compare each new query with each topic's mean embedding and take the closest. That's what BERTopic does when there is no clustering model, and it's the embeddings strategy of `reduce_outliers` applied to new documents. It scored 93.9% and agreed with transform() on 96.7% of queries. It never says \"noise\", so add a similarity threshold if you need one.",
        "Neither route adds topics. When new kinds of document arrive, refit on old and new together, or use BERTopic's online topic modelling (`partial_fit` with incremental models such as IncrementalPCA and MiniBatchKMeans) or `merge_models` to combine a model fitted on new data with the old one.",
      ],
      formula: {
        expr: "topic(d) = argmax over topics c of cos(e_d, mean of e_i for i in c)",
        symbols: [{ sym: "e_d", meaning: "the new document's embedding" }],
        example: "Topic means [0.95, 0.05] and [0.05, 0.95]: the new point [0.8, 0.3] is far closer in angle to the first.",
      },
      lab: { view: "recap-fresh", label: "New queries into fitted topics", task: "Step through held-back queries until the two routes disagree. Which one would you trust for that query?" },
    },
  ],
  guided: "Before opening **Swap one block, run five seeds**, predict which single swap helps most: a different embedder, no UMAP, or k-means. Then, before **New queries into fitted topics**, predict whether the nearest-topic shortcut does better or worse than transform().",
  build: {
    id: "m07-recap",
    title: "Reassign outliers, place new documents and compare settings",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("recap", "p1", "Build topic embeddings and BERTopic's embeddings strategy for reducing outliers.", ["`V[topics == c].mean(axis=0)` for each topic c except −1.", "For a noise document, the cosine with every topic vector is `T @ V[i] / (np.linalg.norm(T, axis=1) * np.linalg.norm(V[i]))`."]),
      part("recap", "p2", "Place new documents by the nearest topic embedding and score them by majority intent.", ["Normalise both sides, then `S = Vnew_unit @ T_unit.T` and `S.argmax(axis=1)`.", "A topic's majority: `np.bincount(y[topics == c]).argmax()`; `major.get(-1)` is None, a miss."]),
      part("recap", "p3", "Summarise per-seed scores and compare two settings run by run.", ["`np.std` without ddof is the standard deviation over the runs themselves.", "Better only if `min(a) > max(b)`; worse only if `max(a) < min(b)`."]),
    ],
  },
  local: [localListing("recap-swap", "MiniLM vs bge-small on all 77 intents, five seeds", ["sentence-transformers", "scikit-learn", "umap-learn", "hdbscan", "bertopic"])],
  checks: [
    { id: "m07-rc-seed", prompt: "Seed 42 gave the default pipeline ARI 0.910; seeds 0–4 give 0.834–0.879. How should you compare a new setting with the defaults?", options: ["Against 0.910, the recorded run", "Run both over the same several seeds and compare the runs, not one number", "Pick the best seed for each", "Average ARI and NPMI"], correctIndex: 1, explanation: "bge-small beats every default run on every seed (0.929–0.933). k-means and mpnet overlap with the defaults, so five seeds can't separate them." },
    { id: "m07-rc-umap", prompt: "Without UMAP, or with PCA to 5 dimensions, HDBSCAN scores about 0.3 with a quarter of the queries as noise. Why?", options: ["PCA is slower", "HDBSCAN needs dense regions to stand out; in 384-D or after a linear projection density is too flat, and UMAP's graph-based layout makes it uneven again", "BERTopic requires UMAP", "The seed changes nothing"], correctIndex: 1, explanation: "Lesson 4 measured it: core distances in 384-D are 0.607 of the median distance, after UMAP 0.015." },
    { id: "m07-rc-outliers", prompt: "A leaf run left 19.4% of queries as noise (ARI 0.355). reduce_outliers lifts it to 0.58–0.61. What does that tell you?", options: ["Always use leaf and reduce outliers", "Reassigning repairs a little but doesn't fix a poor clustering; fix the clustering and keep a threshold for real outliers", "reduce_outliers is broken", "Outliers don't matter"], correctIndex: 1, explanation: "The default run is at 0.910 before any reassignment, and reassignment only adds 0.006–0.010 there." },
  ],
  oneSentence: "BERTopic is a row of replaceable blocks; compare choices over several seeds, where on our queries the embedder matters most and UMAP is indispensable, reassign outliers sparingly, and place new documents with transform() or the nearest topic embedding.",
  deeper: [
    { label: "BERTopic documentation, Outlier reduction", url: "https://maartengr.github.io/BERTopic/getting_started/outlier_reduction/outlier_reduction.html", adds: "All four strategies, thresholds, chaining them, and updating topic words afterwards." },
    { label: "BERTopic documentation, Online Topic Modeling", url: "https://maartengr.github.io/BERTopic/getting_started/online/online.html", adds: "partial_fit with IncrementalPCA and MiniBatchKMeans for documents that keep arriving." },
    { label: "BERTopic documentation, Merge Multiple Fitted Models", url: "https://maartengr.github.io/BERTopic/getting_started/merge/merge.html", adds: "Combining a model fitted on new documents with an existing one, and min_similarity." },
  ],
};
