import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const vectorIndex: DeepLesson = {
  why: [
    "Lessons 3 and 4 searched by scoring every vector: 343 paragraphs, or 849 chunks, one dot product each. That is **exact search**, and its cost grows with the collection. A company's documents cut into chunks easily reach 10 million vectors. At 384 numbers each that is 15.4 GB to hold, and 3.84 billion multiply-adds for every question.",
    "A **vector index** answers the same question with far fewer comparisons, by giving up a little accuracy: it returns *approximately* the nearest vectors (approximate nearest-neighbour search, ANN). The index most systems use is **HNSW**, a graph in which every vector links to a few neighbours. It is offered by faiss, hnswlib and most vector databases. A search walks the graph towards the question instead of scoring everything.",
    "This lesson builds both. You score every paragraph exactly, then walk an HNSW graph built over the same 343 paragraphs. Two numbers measure the graph: recall against exact search, and **comparisons**, meaning similarities computed per question. Comparisons don't depend on your machine; 343 paragraphs are too few for timing to mean anything. Then come filters (\"only this article\", \"only what this user may see\"), where naive approaches fail badly. The \"Run it locally\" listing repeats it all with faiss on 20,239 paragraphs.",
  ],
  worked: [
    { kind: "text", text: "First, what exact search costs. Every question is compared with every stored vector:" },
    {
      kind: "table",
      caption: "What exact search costs (384 float32 numbers per vector)",
      columns: ["collection", "vectors in memory", "multiply-adds per question"],
      rows: [
        ["our 343 paragraphs", "0.53 MB", "131,712"],
        ["1 million chunks", "1.54 GB", "384,000,000"],
        ["10 million chunks", "15.4 GB", "3,840,000,000"],
        ["100 million chunks", "154 GB", "38,400,000,000"],
      ],
      source: "worked/vector-index.py",
    },
    { kind: "text", text: "Now an HNSW graph over our 343 paragraphs, built with M links per paragraph. Every one of the 500 questions searches it, keeping ef candidates while it walks, and its top 10 is compared with exact search's top 10:" },
    {
      kind: "table",
      caption: "HNSW against exact search (500 questions, top 10)",
      columns: ["search", "ef", "recall@10 against exact", "comparisons per question", "gold paragraph in top 10"],
      rows: [
        ["exact search", "-", 1, 343, 0.962],
        ["HNSW, M = 2", 10, 0.557, 58, 0.564],
        ["HNSW, M = 2", 128, 0.951, 212, 0.924],
        ["HNSW, M = 4", 10, 0.889, 72, 0.898],
        ["HNSW, M = 4", 32, 0.986, 123, 0.952],
        ["HNSW, M = 8", 10, 0.944, 83, 0.926],
        ["HNSW, M = 8", 16, 0.975, 104, 0.942],
        ["HNSW, M = 8", 32, 0.994, 150, 0.958],
        ["HNSW, M = 8", 64, 0.999, 224, 0.962],
        ["HNSW, M = 8", 128, 1, 308, 0.962],
        ["HNSW, M = 16", 10, 0.947, 83, 0.928],
        ["HNSW, M = 16", 32, 0.995, 150, 0.958],
      ],
      source: "worked/vector-index.py",
    },
    { kind: "text", text: "Raising ef buys recall with comparisons. M = 8 and M = 16 come out the same. Why? Look at the graphs themselves:" },
    {
      kind: "table",
      caption: "The graphs: layers, links, and greedy search alone",
      columns: ["M", "layers", "mean links on layer 0", "most links on layer 0", "greedy (ef = 1) finds the nearest"],
      rows: [
        [2, 11, 3.1, 4, "83 of 500"],
        [4, 6, 5.9, 8, "235 of 500"],
        [8, 4, 8.1, 16, "304 of 500"],
        [16, 3, 8.3, 24, "290 of 500"],
      ],
      source: "worked/vector-index.py",
    },
    { kind: "text", text: "M is a ceiling, not a target. The rule that chooses neighbours (below) keeps only links that point in different directions, and over 343 paragraphs that settles near 8 whatever M allows. Greedy search alone, always stepping to a better neighbour, finds the nearest paragraph for 304 of 500 questions; the rest stop at a local best. Last, filters. Only some paragraphs may be returned, and there are four ways to search:" },
    {
      kind: "table",
      caption: "Filtered search (M = 8, top 10 allowed)",
      columns: ["filter", "method", "ef", "results returned", "recall@10 against exact", "comparisons per question"],
      rows: [
        ["the question's own article (about 10%)", "pre-filter: exact search of the allowed", "-", 10, 1, 36],
        ["the question's own article (about 10%)", "post-filter: search, then drop", 10, 8.3, 0.819, 83],
        ["the question's own article (about 10%)", "post-filter: search, then drop", 100, 9.96, 0.995, 279],
        ["the question's own article (about 10%)", "walk through all, keep the allowed", 10, 10, 0.982, 106],
        ["the question's own article (about 10%)", "walk only the allowed", 10, 7.76, 0.756, 40],
        ["a random 10%", "pre-filter: exact search of the allowed", "-", 10, 1, 34],
        ["a random 10%", "post-filter: search, then drop", 10, 0.86, 0.086, 83],
        ["a random 10%", "post-filter: search, then drop", 100, 8.58, 0.856, 279],
        ["a random 10%", "walk through all, keep the allowed", 10, 10, 0.986, 273],
        ["a random 10%", "walk only the allowed", 10, 2.41, 0.115, 21],
        ["a random 3%", "pre-filter: exact search of the allowed", "-", 10, 1, 10],
        ["a random 3%", "post-filter: search, then drop", 10, 0.28, 0.028, 83],
        ["a random 3%", "post-filter: search, then drop", 100, 2.62, 0.262, 279],
        ["a random 3%", "walk through all, keep the allowed", 10, 10, 1, 360],
        ["a random 3%", "walk only the allowed", 10, 0.37, 0.037, 19],
      ],
      source: "worked/vector-index.py",
    },
    { kind: "text", text: "Same index, same questions, very different outcomes. A filter that follows the topic leaves most near neighbours allowed, so searching and then filtering works. A random filter of the same size throws most of them away. At 3%, exact search of the 10 allowed paragraphs is both the only correct method and the cheapest." },
  ],
  concept: [
    {
      heading: "Exact search, and why it stops scaling",
      paragraphs: [
        "Exact search is one matrix product: the question's vector against every stored vector, then the k largest. It is always right, which makes it the reference every index is measured against, and it is fast for small collections. For our 343 paragraphs it is 131,712 multiply-adds, nothing for a laptop. Below a few hundred thousand vectors it is often the right choice: no index to build, update or tune.",
        "Its cost is linear in the collection. Ten million chunks take 15.4 GB as float32 and 3.84 billion multiply-adds per question. That is too slow for many users at once, and the memory has to sit somewhere fast. Quantisation (lesson 3's int8 codes) cuts the memory by four but still scores everything. To score less, you need structure: a way to go straight to the right neighbourhood.",
      ],
      mistake: "Reaching for a vector database before measuring exact search. For a few thousand documents a numpy matrix product answers in well under a millisecond, with perfect recall and nothing to tune.",
      lab: { view: "index-tradeoff", label: "Recall against cost", task: "Find exact search on the chart (the dashed line at 343). Which settings get above 99% recall, and how many comparisons do they need?" },
    },
    {
      heading: "A graph of neighbours, and greedy search's trap",
      paragraphs: [
        "Link every vector to a few of its nearest neighbours and you get a **proximity graph**. To search it, start somewhere, score the starting vector's neighbours against the question, move to the best one, and repeat until no neighbour is better. Each step scores a handful of vectors instead of all of them. If the graph also has some long links, a walk crosses the collection in a few hops: a small world.",
        "Greedy walking has a trap. It stops at a **local best**: a vector better than all its neighbours but not the nearest overall. On our graph with M = 8, greedy search finds the true nearest paragraph for 304 of 500 questions. The fix is a wider search. Keep the **ef** best vectors found so far, always expand the best candidate not yet expanded, and stop only when that candidate is worse than all ef results. A larger ef walks through dips that stop a greedy walk, at the price of more comparisons. With ef = 10, the norm question from lesson 4 finds its nearest paragraph in 70 comparisons; greedy search misses it.",
      ],
      formula: {
        expr: "stop when  sim(best unexpanded candidate) < sim(worst of the ef results)",
        symbols: [
          { sym: "ef", meaning: "how many results the search keeps while walking (at least k)" },
          { sym: "comparisons", meaning: "vectors scored, the cost that grows with ef" },
        ],
        example: "M = 8: ef = 10 makes 83 comparisons per question, ef = 32 makes 150; exact search makes 343.",
      },
      mistake: "Setting ef below the number of results you want to save time. The search has to keep at least k results, so at k = 10, ef = 10 is the floor, not a cheap setting.",
      lab: { view: "index-walk", label: "One search, walked through the graph", task: "Set ef to 1 on the norm question: where does the walk stop? Raise ef one step at a time until the nearest paragraph is found. How many comparisons did that take?" },
    },
    {
      heading: "HNSW: layers, M and the neighbour rule",
      paragraphs: [
        "HNSW (Malkov and Yashunin) adds layers. Every vector is on layer 0. A random few also go up to layer 1, fewer still to layer 2, and so on: each vector's top layer is drawn as ⌊−ln(u)·mL⌋ with mL = 1/ln(M). Upper layers are sparse, so their links are long. A search starts at the top, walks greedily to the best vector there, drops a layer and continues, then runs the ef-wide search on layer 0. The upper layers act as express lanes into the right region; that's what keeps search cost growing roughly with the logarithm of the collection.",
        "**M** caps the links per vector: M on upper layers, 2M on layer 0, the paper's recommendation; it suggests M between 5 and 48. Links aren't just the M nearest. A **neighbour rule** takes candidates nearest first and keeps one only if it is closer to the new vector than to every neighbour already kept. So links point in different directions, which keeps clusters connected to each other. On our data this rule keeps about 8 links on layer 0 whether M is 8 or 16, which is why the two behave the same. M = 2 is too sparse: 11 layers, 3 links each, and 55.7% recall at ef = 10.",
        "Building is search too: each new vector searches the graph with **efConstruction** (40 here, faiss's default) to find its candidates, then links in. More effort at build time gives a better graph and costs nothing at query time, apart from memory for the links.",
      ],
      formula: {
        expr: "level = ⌊−ln(u) · mL⌋,  u uniform in (0, 1],  mL = 1 / ln(M)",
        symbols: [
          { sym: "M", meaning: "links per vector on upper layers; 2M on layer 0" },
          { sym: "mL", meaning: "sets how fast layers thin out: about 1 in M vectors reaches the next layer" },
        ],
        example: "M = 8, 343 paragraphs: 46 on layer 1, 5 on layer 2, 1 on layer 3.",
      },
      mistake: "Raising M to fix recall. It costs memory and build time, and past a point the neighbour rule doesn't use it: on our graphs M = 16 links no more than M = 8. Raise ef first; it costs nothing until query time.",
      lab: { view: "index-tradeoff", label: "Recall against cost", task: "Compare the M = 8 and M = 16 curves, then M = 2. Which choice changes the trade-off, and which doesn't?" },
    },
    {
      heading: "Measuring an index: against exact search, then against answers",
      paragraphs: [
        "An index's **recall@k** compares its top k with exact search's top k for the same questions. It measures what the index loses, not whether the answers are right, because exact search has its own errors (lesson 3). Report it with the cost: comparisons, or time on your hardware. Then a curve: as ef grows, recall rises and so does cost. Pick the cheapest setting that meets your target.",
        "Then ask what the misses cost downstream. At M = 8 and ef = 10 the index finds 94.4% of the exact top 10, and the gold paragraph reaches the top 10 for 92.6% of questions against exact search's 96.2%. At ef = 32 that is 95.8%, and at ef = 64 the gap is gone. Lost neighbours are sometimes the ones that mattered.",
        "Other index families make the same trade. **IVF** clusters the vectors and searches only the nprobe nearest clusters. With K clusters out of N vectors a question costs about K + nprobe·N/K comparisons, smallest near K = √(nprobe·N). **Product quantisation** compresses vectors into short codes so more fit in memory. On 20,239 SQuAD paragraphs in faiss (the listing), HNSW with M = 16 reaches 97.4% recall in 701 comparisons per question, 29 times fewer than exact search. IVF with 128 clusters needs 2,755 comparisons (nprobe = 16) for 94.8%.",
      ],
      mistake: "Reporting an index's recall against the gold answers, or its speed without its recall. Both hide the trade: compare against exact search on your own vectors, at a stated cost.",
      lab: { view: "index-tradeoff", label: "Recall against cost", task: "Pick M = 8 and step ef from 10 to 128. Where does the gold column catch up with exact search's 96.2%, and what does that setting cost?" },
    },
    {
      heading: "Filters: before, after, or during the walk",
      paragraphs: [
        "Real searches come with conditions: only this product's manuals, only documents this user may see, only this year. There are three basic ways. **Pre-filtering** finds the allowed vectors first, then searches them exactly. It is always right, and costs one comparison per allowed vector, so it is cheap when the filter is selective and expensive when it is not. **Post-filtering** searches the index as usual, then drops results that aren't allowed. It is cheap, but it can return fewer than k results, or none.",
        "Which works depends on how the filter relates to the question, not only its size. Filtered to the question's own article (about 10% of paragraphs), post-filtering at ef = 10 returns 8.3 of 10 results: the nearest paragraphs are mostly in that article anyway. Filtered to a random 10%, it returns 0.86. Raising ef to 100 helps (8.58) at 279 comparisons, nearly exact search's cost. ACORN (Patel et al.) calls this query correlation and shows post-filtering's cost exploding when the filter is uncorrelated with the question.",
        "Filtering during the walk comes in two forms. Walking through every vector but keeping only allowed results always fills the top 10. But with a random 3% allowed it scores 360 vectors per question, more than exact search of everything. Walking only on allowed vectors cuts the graph into pieces, and the search gets stranded: 0.37 results. Systems mix them: ACORN, for one, builds its graph with filters in mind and falls back to exact search of the allowed vectors when a filter is very selective.",
      ],
      mistake: "Adding a metadata filter after the vector search and trusting the results. With a selective or unrelated filter, many searches quietly return few or no results; count how many come back.",
      lab: { view: "index-filter", label: "Filtered search, four ways", task: "Switch from the question's own article to a random 10%, then to 3%. Which method keeps working, and which becomes the cheapest?" },
    },
  ],
  guided: "Before opening **One search, walked through the graph**, predict how many of 343 paragraphs a search with M = 8 and ef = 10 will score. Check it on the norm question, then set ef to 1 and explain why the walk stops where it does. Finish in **Filtered search, four ways**: predict which method fails when only a random 3% may be returned, then check.",
  build: {
    id: "m09-vector-index",
    title: "Search exactly, walk an HNSW graph, and filter",
    packages: ["numpy"],
    data: "m09",
    parts: [
      part("vector-index", "p1", "Price exact search, run it with and without a filter, and measure recall of one result list against another.", ["Bytes: n × dim × 4 (float32). Multiply-adds: n × dim.", "Sort the candidate ids by `(-s[j], j)` and take the first k; the comparisons are the number of candidates."]),
      part("vector-index", "p2", "Write the best-first search of one graph layer; the layered HNSW search around it is given.", ["Stop when `len(W) >= ef and s < W[0][0]`: W is a min-heap, so W[0] is the worst result.", "A neighbour joins C (and W, if keep allows) only when `len(W) < ef or se > W[0][0]`; pop W's worst once it holds more than ef."]),
      part("vector-index", "p3", "Filter three ways, pre, post and during the walk, and compare what each returns and costs.", ["Post-filter: `ids, n = hnsw_search(G[8], qi, ef)`, then keep the allowed ids, up to 10.", "During the walk: pass `keep=lambda i: i in allowed` to hnsw_search and take the first 10."]),
    ],
  },
  local: [localListing("index-squad", "Exact search, HNSW and IVF in faiss on all of SQuAD 2.0", ["faiss-cpu", "sentence-transformers", "torch"])],
  checks: [
    { id: "m09-ix-recall", prompt: "With M = 8 and ef = 10, the index finds 94.4% of exact search's top 10. Is that the share of questions answered correctly?", options: ["Yes, recall is recall", "No: it compares with exact search. The gold paragraph reaches the top 10 for 92.6%, against 96.2% for exact search", "No: it is always higher than accuracy", "Yes, if the vectors are normalised"], correctIndex: 1, explanation: "An index's recall says what it loses relative to exact search. What that costs the answers is measured separately: here the gap is 3.6 points at ef = 10 and closes at ef = 64." },
    { id: "m09-ix-ef", prompt: "Greedy search (ef = 1) finds the nearest paragraph for 304 of 500 questions. What does a larger ef change?", options: ["Nothing: the graph is the same", "The search keeps more candidates, so it walks through local bests that stop a greedy walk, at the price of more comparisons", "It adds links to the graph", "It skips the upper layers"], correctIndex: 1, explanation: "ef is a search-time setting: the walk keeps the ef best so far and stops only when its best unexpanded candidate is worse than all of them. Building the graph again is never needed." },
    { id: "m09-ix-filter", prompt: "Only a random 3% of vectors may be returned. Which method gives a full, correct top 10 at the lowest cost?", options: ["Post-filtering at ef = 10", "Walking the graph and keeping only allowed results", "Exact search of the allowed vectors (pre-filtering)", "Walking only through allowed vectors"], correctIndex: 2, explanation: "Post-filtering returned 0.28 results, walking only the allowed 0.37. Walking through everything fills the top 10 but scores 360 vectors per question. Exact search of the 10 allowed paragraphs is right and costs 10." },
  ],
  oneSentence: "Exact search scores everything and stops scaling at millions of vectors; an HNSW graph walks to the nearest ones in far fewer comparisons, so tune it by recall against exact search at a cost you can afford, check what its misses cost your answers, and search selective filters exactly.",
  deeper: [
    { label: "Malkov & Yashunin 2018, Efficient and robust approximate nearest neighbor search using HNSW graphs", url: "https://arxiv.org/abs/1603.09320", adds: "The algorithms built here (search, insertion, the neighbour heuristic) and the parameter advice: mL = 1/ln(M), 2M links on layer 0, M from 5 to 48." },
    { label: "Douze et al. 2024, The Faiss library", url: "https://arxiv.org/abs/2401.08281", adds: "Inverted files, product quantisation and graph indexes side by side, with the K + nprobe·N/K cost of IVF and how to choose K." },
    { label: "Patel et al. 2024, ACORN: performant and predicate-agnostic search over vector embeddings and structured data", url: "https://arxiv.org/abs/2403.04871", adds: "Why pre- and post-filtering break down as filters get selective or uncorrelated with the query, and a graph index built to search with filters." },
  ],
};
