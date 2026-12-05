# Module 07 coverage checklist (Text Clustering and Topic Modeling)

Status: **plan approved 2026-12-03 (BANKING77, 9 lessons). All 9 lessons built. Lesson 9: pipeline_swaps over seeds 0–4 — bge-small 0.931 beats the defaults (0.863) on every seed (also on 77 intents, listing recap-swap), mpnet 0.827 and k-means(18) 0.897 overlap, PCA5 0.326 and no reduction 0.304 (deterministic) fail; reduce_outliers adds 0.006–0.010 on the default run, 0.22–0.26 on leaf5; held-back queries: transform 92.2% (seed mean 86.8%), nearest topic embedding 93.9%, same topic for 174/180. Lesson 8: the 54 recorded gemma4:12b prompts still match the data (pinned by a test via deep/names.ts); keywords-only names fail when a few queries inject words (change_pin → "PIN and Vacation Inquiries") or stop words removed "top up"; docs-only fails on narrow representative docs (near-duplicates tie; argpartition picks arbitrarily); Flan-T5-base (248M) gives 9/18 generic names; an embedding judge (scripts/record-m07-name-sims.py → data/name-sims.json, MiniLM and bge-small) ranks c-TF-IDF words (16–17/18) above gemma names (15/18) because intent ids reuse query words. No local listing yet: transformers 5 removed text2text-generation (BERTopic's Flan example), and the Ollama listing needs Ollama running to capture. Lesson 7: c-TF-IDF reproduced exactly (numpy and TS); sklearn's English stop list drops "top"/"up" (and bigrams can't rescue them: stop words go before n-grams); on the 540-query subset KeyBERTInspired names the intent in 7 of 18 topics, but on all 77 intents it names 51 of 56, the best of four (still lowest diversity); keeping stop words gives the best NPMI, so scores only catch broken settings. BERTopic's MMR returns its picks in c-TF-IDF order. Lesson 6: after UMAP, HDBSCAN's noise marks queries between intents, not off-topic ones (the off-topic query is noise in 384-D but inside exchange_rate after UMAP; lesson 3 corrected); min_cluster_size 30 = intent size collapses to 7 clusters. Lesson 5: the recorded default (seed 42, ARI 0.910) is above all five other seeds (0.834–0.878, mean 0.863); later lessons should quote seed means. Lesson 4 finds our 384-D queries behave like ~10-D random points (core distance / median 0.607), so the reason to reduce is flat density, not the full curse; UMAP keeps fewer exact neighbours than PCA 20 but packs them tight (0.015). Lesson 2 keeps MiniLM (BERTopic's default) although bge-small scores higher; lesson 9 must show the swap.** Data pipeline:
`make-m07-banking-data.mjs` (18 intents × 30 queries, plus 10 new queries per intent) → `record-m07-pipeline.mjs`
(Docker, pinned; `M07_IMAGE=<tag>` reuses a prebuilt image) → `recordings/07-topic-names.mjs` (gemma4:12b, 3 prompt
variants × 18 topics) → `make-m07-lesson-data.mjs` (`data/lesson.json`).

Default pipeline = BERTopic's own defaults (UMAP n_neighbors 15, 5 components, min_dist 0, cosine; HDBSCAN
min_cluster_size 10), chosen before looking at scores: 18 topics, ARI 0.910, 5 outliers. Our numpy c-TF-IDF equals
BERTopic's weights (counts L1-normalised per class, `avg = int(mean words per class)`); word order can differ on ties. Checked against the owner's reference book (*Hands-On Large Language
Models*, ch. 5, in git-ignored `reference/`) as a **topic checklist only**: no text, figures, code or example data is
taken from it. The book uses arXiv cs.CL abstracts; we use BANKING77 (as Module 06), so every cluster can be scored
against the real intent labels that the pipeline never sees.

## Today's module vs the book

The current module has 9 one-paragraph steps on 60 hand-written comments with 6 themes. It shows the pipeline but
teaches nothing you could implement, and 60 comments built to separate cleanly can't show where clustering fails
(Module 06 found the same with its 60 tickets).

| Topic in the book (ch. 5) | Today | Planned lesson |
| --- | --- | --- |
| Why cluster: exploration, outliers, faster labelling, finding mislabelled data | one line | 1 `cluster-goal` |
| Pipeline: embed → reduce → cluster | yes | 1, then one lesson per stage |
| Choosing an embedding model for clustering (MTEB clustering scores, small models) | no | 2 `embed-docs` |
| Curse of dimensionality as the reason to reduce | histogram only | 4 `reduce` |
| PCA vs UMAP, information loss | no PCA | 4 `reduce` |
| UMAP parameters: n_components (5–10 for clustering), min_dist 0, cosine metric, random_state | 2-D only | 5 `umap` |
| k-means vs density clustering; not knowing k; outliers not forced into a cluster | contrast only | 3 `kmeans`, 6 `hdbscan` |
| HDBSCAN, DBSCAN, min_cluster_size, EOM | yes, shallow | 6 `hdbscan` |
| Inspecting clusters by reading members; 2-D plots distort, so humans must check | no | 1, 5 |
| Classic topic models (LDA) and bag-of-words | no | 7 `topic-words` (contrast only) |
| c-TF-IDF: class term frequency, the IDF formula, CountVectorizer, stop words | formula only | 7 `topic-words` |
| BERTopic modularity (swap any block, k-means for no outliers), reduce_outliers | no | 8 `llm-names`, 9 `recap` |
| BERTopic variants (guided, supervised, hierarchical, dynamic, online, zero-shot…) | no | 9 `recap` (Go deeper) |
| Exploring topics: topic info, find a topic by search term, visualisations | no | 7, 9 |
| Representation models: KeyBERTInspired reranking, MMR diversity | no | 7 `topic-words` |
| Generative labels: one call per topic, keywords + representative docs in the prompt; small vs large models | recording only | 8 `llm-names` |

## Added beyond the book (primary sources)

- **Scoring clusters**: purity, ARI (Hubert & Arabie 1985), NMI/AMI (Vinh et al. 2010) against hidden labels, and the
  silhouette when there are no labels → lesson 1. The book never measures a clustering; we score every setting.
- k-means from scratch, k-means++ (Arthur & Vassilvitskii 2007), choosing k → lesson 3.
- Distance concentration measured (Beyer et al. 1999), PCA by SVD with explained variance → lesson 4.
- UMAP's graph (σ, ρ, fuzzy union) from McInnes et al. 2018; trustworthiness as a neighbour-preservation score → lesson 5.
- HDBSCAN in full: core distance, mutual reachability, MST, condensed tree, stability, EOM vs leaf, GLOSH
  (Campello et al. 2013/2015) → lesson 6.
- Topic quality: coherence (NPMI) and diversity; how the LLM's names compare to the real intent names → lessons 7–8.
- Seed variance: the same pipeline over several UMAP seeds, so no lesson rests on one lucky run.

## Proposed lessons (9, Module 06's deep format)

| # | id | Build it (Python, in the browser) | Measured on |
| --- | --- | --- | --- |
| 1 | `cluster-goal` | contingency table, purity, ARI | BANKING77 subset with labels hidden |
| 2 | `embed-docs` | cosine kNN, neighbour-label agreement | TF-IDF vs MiniLM vs a clustering-strong embedder |
| 3 | `kmeans` | Lloyd's algorithm, k-means++, silhouette | k sweep, inertia vs ARI |
| 4 | `reduce` | distance concentration, PCA by SVD | 384-D vs PCA vs UMAP before clustering |
| 5 | `umap` | kNN graph with σ/ρ weights, trustworthiness | n_neighbors / min_dist / n_components sweep |
| 6 | `hdbscan` | core distance, mutual reachability, MST, cut | min_cluster_size sweep: ARI and % noise |
| 7 | `topic-words` | c-TF-IDF, MMR | keywords vs real intent names, NPMI |
| 8 | `llm-names` | prompt builder, representative docs | gemma4:12b names recorded, compared to intents |
| 9 | `recap` | full pipeline + outlier reassignment | one end-to-end run, seed variance |

Recordings: Python sweeps (umap-learn, hdbscan, scikit-learn, BERTopic, pinned versions, Docker) and gemma4:12b via
local Ollama at temperature 0, as Modules 05–06. The browser Stage keeps the live UMAP → HDBSCAN → c-TF-IDF pipeline.
