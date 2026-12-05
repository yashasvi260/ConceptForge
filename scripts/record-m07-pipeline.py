# Module 07: every measurement the clustering lessons cite, on the BANKING77 corpus (labels used only for scoring).
# Run through scripts/record-m07-pipeline.mjs (python:3.12-slim, pinned packages, CPU).
import base64, json, sys, time, warnings
import numpy as np, torch, transformers, sklearn, sentence_transformers, umap, hdbscan, bertopic
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score as ari, adjusted_mutual_info_score as ami, silhouette_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

warnings.filterwarnings("ignore")
torch.manual_seed(0); torch.set_num_threads(4)
log = lambda *a: print(*a, file=sys.stderr, flush=True)
D = json.load(open("/data/banking.json"))
ids = [l["id"] for l in D["labels"]]
docs = [d["text"] for d in D["docs"]]; y = np.array([ids.index(d["label"]) for d in D["docs"]])
fresh = [d["text"] for d in D["fresh"]]; y_new = np.array([ids.index(d["label"]) for d in D["fresh"]])
theme = np.array([sorted({l["theme"] for l in D["labels"]}).index(D["labels"][i]["theme"]) for i in y])
from importlib.metadata import version
R = {"versions": {p: version(p) for p in ("torch", "transformers", "sentence-transformers", "scikit-learn", "umap-learn", "hdbscan", "bertopic")}, "threads": 4}
r4 = lambda x: round(float(x), 4)
SEEDS = [0, 1, 2, 3, 4]

def purity(labels, truth=y):
    """Share of points whose cluster's majority label is their own label (noise points count as wrong)."""
    ok = 0
    for c in set(labels.tolist()) - {-1}:
        ok += np.bincount(truth[labels == c]).max()
    return ok / len(truth)

def score(labels, truth=y):
    m = labels != -1
    return {"clusters": int(len(set(labels.tolist()) - {-1})), "noise": r4(1 - m.mean()), "ari": r4(ari(truth, labels)), "ami": r4(ami(truth, labels)),
            "ari_clustered": r4(ari(truth[m], labels[m])) if m.sum() > 1 else None, "purity": r4(purity(labels, truth))}

def mean_sd(rows, keys=("ari", "ami", "purity", "noise", "clusters")):
    return {k: {"mean": r4(np.mean([r[k] for r in rows])), "sd": r4(np.std([r[k] for r in rows])), "min": r4(min(r[k] for r in rows)), "max": r4(max(r[k] for r in rows))} for k in keys}

# ---------------------------------------------------------------- embeddings (lesson 2)
t0 = time.time()
MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "mpnet": "sentence-transformers/all-mpnet-base-v2", "bge_small": "BAAI/bge-small-en-v1.5"}
E, Enew = {}, {}
for k, name in MODELS.items():
    st = SentenceTransformer(name, device="cpu")
    E[k] = st.encode(docs, normalize_embeddings=True, batch_size=64); Enew[k] = st.encode(fresh, normalize_embeddings=True, batch_size=64)
    if k == "minilm": ST = st
tf = TfidfVectorizer(sublinear_tf=True, stop_words="english"); T = tf.fit_transform(docs + fresh)
E["tfidf"] = T[: len(docs)].toarray(); E["tfidf"] /= np.maximum(np.linalg.norm(E["tfidf"], axis=1, keepdims=True), 1e-12)
log("embeddings", round(time.time() - t0, 1), "s")

def knn_agreement(X, k=10):
    S = X @ X.T; np.fill_diagonal(S, -np.inf); nn = np.argsort(-S, axis=1)[:, :k]
    return float((y[nn] == y[:, None]).mean())

R["embedders"] = {}
for k in ["tfidf", "minilm", "mpnet", "bge_small"]:
    X = E[k]
    km = [score(KMeans(18, n_init=10, random_state=s).fit_predict(X)) for s in SEEDS]
    R["embedders"][k] = {"model": MODELS.get(k, "TF-IDF (scikit-learn, English stop words)"), "dim": int(X.shape[1]), "knn10": r4(knn_agreement(X)), "kmeans18": mean_sd(km, ("ari", "ami", "purity"))}
    log("embedder", k, R["embedders"][k]["knn10"], R["embedders"][k]["kmeans18"]["ari"]["mean"])

# ---------------------------------------------------------------- scoring baselines (lesson 1)
X = E["minilm"]
rng = np.random.default_rng(0)
R["baselines"] = {
    "random18": mean_sd([score(rng.integers(0, 18, len(y))) for _ in range(20)], ("ari", "ami", "purity")),
    "one_cluster": score(np.zeros(len(y), int)),
    "singletons": {k: v for k, v in score(np.arange(len(y))).items() if k != "ari_clustered"},
    "themes_as_clusters": score(theme),
    "truth": score(y),
}
# a worked example: how purity rewards many clusters while ARI does not
R["baselines"]["silhouette_truth"] = r4(silhouette_score(X, y, metric="cosine"))
R["baselines"]["kmeans_by_k"] = {str(k): score(KMeans(k, n_init=10, random_state=0).fit_predict(X)) for k in (6, 18, 54, 180)}

# ---------------------------------------------------------------- k-means (lesson 3)
sweep = []
for k in list(range(2, 41, 2)) + [18]:
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    sweep.append({"k": k, "inertia": r4(m.inertia_), "silhouette": r4(silhouette_score(X, m.labels_, metric="cosine")), **score(m.labels_)})
sweep.sort(key=lambda r: r["k"]); R["kmeans_sweep"] = [dict(t) for t in {tuple(r.items()) for r in sweep}]; R["kmeans_sweep"].sort(key=lambda r: r["k"])
inits = {}
for init in ("random", "k-means++"):
    rows = []
    for s in range(20):
        m = KMeans(18, init=init, n_init=1, random_state=s).fit(X)
        rows.append({"inertia": m.inertia_, "iters": m.n_iter_, "ari": ari(y, m.labels_)})
    inits[init] = {k: {"mean": r4(np.mean([r[k] for r in rows])), "min": r4(min(r[k] for r in rows)), "max": r4(max(r[k] for r in rows))} for k in ("inertia", "iters", "ari")}
R["kmeans_init"] = inits

# The exercises' own numpy k-means from three kinds of start, 100 seeds each: plain k-means++ barely beats random
# starts here; scikit-learn's greedy variant (2 + ln k candidates per centre) is what makes the difference.
Xd = X.astype(np.float64)
def sqd(Z, C): return np.maximum((Z ** 2).sum(1)[:, None] - 2 * Z @ C.T + (C ** 2).sum(1)[None, :], 0)
def lloyd(Z, C, max_iter=100):
    lab = sqd(Z, C).argmin(1)
    for it in range(1, max_iter + 1):
        C = np.array([Z[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(len(C))])
        new = sqd(Z, C).argmin(1)
        if (new == lab).all(): break
        lab = new
    return lab, float(sqd(Z, C)[np.arange(len(Z)), lab].sum()), it
def start_random(Z, k, rng): return Z[rng.choice(len(Z), k, replace=False)]
def start_pp(Z, k, rng, trials=1):
    C = [Z[rng.integers(len(Z))]]; d = sqd(Z, C[0][None])[:, 0]
    for _ in range(k - 1):
        cand = rng.choice(len(Z), trials, p=d / d.sum())
        nds = [np.minimum(d, sqd(Z, Z[c][None])[:, 0]) for c in cand]
        b = int(np.argmin([nd.sum() for nd in nds])); C.append(Z[cand[b]]); d = nds[b]
    return np.array(C)
starts = {"random": start_random, "k-means++": start_pp, "greedy k-means++": lambda Z, k, rng: start_pp(Z, k, rng, 2 + int(np.log(k)))}
R["kmeans_numpy"] = {}
for name, start in starts.items():
    rows = []
    for s in range(100):
        C0 = start(Xd, 18, np.random.default_rng(s)); lab, inertia, it = lloyd(Xd, C0)
        rows.append({"start": float(sqd(Xd, C0).min(1).sum()), "inertia": inertia, "iters": it, "ari": ari(y, lab)})
    R["kmeans_numpy"][name] = {k: {"mean": r4(np.mean([r[k] for r in rows])), "min": r4(min(r[k] for r in rows)), "max": r4(max(r[k] for r in rows))} for k in rows[0]}
sk = [KMeans(18, n_init=1, random_state=s).fit(X) for s in range(100)]
R["kmeans_numpy"]["scikit-learn"] = {"start": None, **{k: {"mean": r4(np.mean(v)), "min": r4(min(v)), "max": r4(max(v))} for k, v in
    (("inertia", [m.inertia_ for m in sk]), ("iters", [m.n_iter_ for m in sk]), ("ari", [ari(y, m.labels_) for m in sk]))}}
# One k = 18 run kept whole: every query's cluster and distance to its centre, and where the held-back queries land.
m18 = KMeans(18, n_init=10, random_state=0).fit(X)
R["kmeans18"] = {"assign": m18.labels_.tolist(), "dist": np.round(np.linalg.norm(X - m18.cluster_centers_[m18.labels_], axis=1), 4).tolist(),
                 "fresh_assign": m18.predict(Enew["minilm"]).tolist(), "score": score(m18.labels_)}
log("kmeans numpy", {k: v["ari"]["mean"] for k, v in R["kmeans_numpy"].items()})
log("kmeans done")

# ---------------------------------------------------------------- dimensions (lesson 4)
def contrast(Z, n=200):
    """Mean over query points of (farthest - nearest) / nearest Euclidean distance to the other points."""
    out = []
    for i in range(min(n, len(Z))):
        d = np.linalg.norm(Z - Z[i], axis=1); d = np.delete(d, i); out.append((d.max() - d.min()) / d.min())
    return r4(np.mean(out))
gen = np.random.default_rng(1)
R["concentration"] = {"uniform": {str(d): contrast(gen.random((540, d))) for d in (2, 10, 100, 384)}, "minilm_384": contrast(X)}
S = X @ X.T; iu = np.triu_indices(len(X), 1); sims = S[iu]
same = (y[:, None] == y[None, :])[iu]
R["similarities"] = {"quantiles": {str(q): r4(np.quantile(sims, q)) for q in (0.05, 0.1, 0.5, 0.9, 0.95)}, "same_mean": r4(sims[same].mean()), "diff_mean": r4(sims[~same].mean()),
                     "hist": np.histogram(sims, bins=40, range=(-0.2, 1.0))[0].tolist()}
pca = PCA(random_state=0).fit(X); cum = np.cumsum(pca.explained_variance_ratio_)
R["pca"] = {"explained_first": [r4(v) for v in pca.explained_variance_ratio_[:10]], "cumulative": {str(k): r4(cum[k - 1]) for k in (2, 5, 10, 50, 100)}, "for_80": int(np.searchsorted(cum, 0.8) + 1), "for_95": int(np.searchsorted(cum, 0.95) + 1)}

def hdb(Z, mcs=10, **kw):  # 10 = BERTopic's default min_cluster_size
    return hdbscan.HDBSCAN(min_cluster_size=mcs, **kw).fit_predict(Z)
def umap_fit(n_neighbors=15, n_components=5, min_dist=0.0, seed=42, data=X):
    return umap.UMAP(n_neighbors=n_neighbors, n_components=n_components, min_dist=min_dist, metric="cosine", random_state=seed).fit_transform(data)
spaces = {"raw_384": X}
for k in (2, 5, 10, 50): spaces[f"pca_{k}"] = PCA(k, random_state=0).fit_transform(X)
for k in (2, 5, 10): spaces[f"umap_{k}"] = umap_fit(n_components=k)
R["before_clustering"] = {name: {"hdbscan10": score(hdb(Z)), "kmeans18": score(KMeans(18, n_init=10, random_state=0).fit_predict(Z))} for name, Z in spaces.items()}

def pdist(Z):
    s = (Z ** 2).sum(1); return np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))
def nn10(Dm):
    Dm = Dm.copy(); np.fill_diagonal(Dm, np.inf); return np.argsort(Dm, axis=1, kind="stable")[:, :10]
def core_ratio(Dm):
    """Mean distance to the 10th other point (HDBSCAN's core distance at min_samples = 10) over the median pairwise distance."""
    return r4(np.sort(Dm, axis=1)[:, 10].mean() / np.median(Dm[np.triu_indices(len(Dm), 1)]))
REF = nn10(pdist(X))
def geometry(Z):
    Dm = pdist(Z); nn = nn10(Dm)
    return {"keep10": r4(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(nn, REF)])), "agree10": r4((y[nn] == y[:, None]).mean()), "core_ratio": core_ratio(Dm)}
Zp = pca.transform(X)
R["reduce"] = {
    "uniform": {str(d): {"contrast": contrast(U), "core_ratio": core_ratio(pdist(U))} for d in (2, 5, 10, 20, 50, 100, 384) for U in [np.random.default_rng(1).random((540, d))]},
    "explained": [r4(v) for v in pca.explained_variance_ratio_[:50]],
    "pca_sweep": [{"dims": k, "variance": r4(cum[k - 1]), **geometry(Zp[:, :k]), "hdbscan10": score(hdb(Zp[:, :k])),
                   "kmeans18": score(KMeans(18, n_init=10, random_state=0).fit_predict(Zp[:, :k]))} for k in (2, 3, 5, 10, 20, 30, 50, 100)],
    "spaces": {name: geometry(Z) for name, Z in spaces.items()},
}
log("reduce", {k: v["core_ratio"] for k, v in R["reduce"]["spaces"].items()})
log("dimensions done")

# ---------------------------------------------------------------- UMAP (lesson 5)
grid = []
for nn in (5, 15, 30, 50):
    for md in (0.0, 0.1, 0.5):
        for nc in (2, 5, 10):
            Z = umap_fit(nn, nc, md)
            grid.append({"n_neighbors": nn, "min_dist": md, "n_components": nc, "trust10": r4(trustworthiness(X, Z, n_neighbors=10, metric="cosine")), **score(hdb(Z))})
R["umap_grid"] = grid
R["umap_seeds"] = mean_sd([score(hdb(umap_fit(seed=s))) for s in SEEDS])
spread = []
for nn, md, nc in [(5, 0.0, 5), (15, 0.0, 5), (30, 0.0, 5), (50, 0.0, 5), (15, 0.1, 5), (15, 0.5, 5), (15, 0.0, 2), (15, 0.0, 10)]:
    rows = []
    for s in SEEDS:
        Z = umap_fit(nn, nc, md, seed=s)
        rows.append({**score(hdb(Z)), "trust10": r4(trustworthiness(X, Z, n_neighbors=10, metric="cosine"))})
    spread.append({"n_neighbors": nn, "min_dist": md, "n_components": nc, **mean_sd(rows, ("ari", "noise", "clusters", "trust10"))})
R["umap_seed_spread"] = spread
R["umap_ab"] = {str(md): [r4(v) for v in umap.umap_.find_ab_params(1.0, md)] for md in (0.0, 0.1, 0.5)}
log("umap done")

# ---------------------------------------------------------------- HDBSCAN (lesson 6)
Z5 = umap_fit()  # the default space (BERTopic's UMAP defaults): n_neighbors 15, 5 components, min_dist 0, cosine, seed 42
R["hdbscan_sweep"] = []
for mcs in (5, 10, 15, 20, 30, 40, 60, 90):
    row = {"min_cluster_size": mcs}
    for method in ("eom", "leaf"):
        row[method] = score(hdb(Z5, mcs, cluster_selection_method=method))
    row["seeds_eom"] = mean_sd([score(hdb(umap_fit(seed=s), mcs)) for s in SEEDS], ("ari", "noise", "clusters"))
    R["hdbscan_sweep"].append(row)
# Reference for the lesson 6 exercises and labs, on the coordinates stored for the browser (rounded to 3 decimals).
Zr = np.round(Z5, 3)
hr = hdbscan.HDBSCAN(min_cluster_size=10).fit(Zr)
R["hdbscan_ref"] = {"labels": hr.labels_.tolist(), "glosh": np.round(hr.outlier_scores_, 4).tolist(),
                    "tree_default": r4(hr.single_linkage_tree_.to_numpy()[:, 2].sum()),
                    "tree_exact": r4(hdbscan.HDBSCAN(min_cluster_size=10, approx_min_span_tree=False).fit(Zr).single_linkage_tree_.to_numpy()[:, 2].sum()),
                    "persistence": np.round(hr.cluster_persistence_, 4).tolist()}
R["min_samples"] = {str(ms): score(hdb(Z5, 10, min_samples=ms)) for ms in (1, 5, 10, 30)}
R["dbscan"] = [{"eps": eps, **score(DBSCAN(eps=eps, min_samples=5).fit_predict(Z5))} for eps in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2)]
# themes: do the big clusters line up with the broad themes?
R["hdbscan_vs_theme"] = {str(m): {"intent": score(hdb(Z5, m)), "theme": score(hdb(Z5, m), theme)} for m in (10, 60, 90)}
log("hdbscan done")

# ---------------------------------------------------------------- topics (lessons 7-9): BERTopic
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from bertopic.vectorizers import ClassTfidfTransformer

def make(seed=42, mcs=10, method="eom", umap_model=None, hdbscan_model=None, **kw):
    """BERTopic with its own default UMAP and HDBSCAN settings, plus a fixed seed; either block can be swapped."""
    return BERTopic(embedding_model=ST, umap_model=umap_model or umap.UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
                    hdbscan_model=hdbscan_model or hdbscan.HDBSCAN(min_cluster_size=mcs, cluster_selection_method=method, prediction_data=True), **kw)

def majority(topics):
    """Each topic's majority intent (by id), so names and keywords can be set beside the real intent."""
    out = {}
    for t in sorted(set(topics) - {-1}):
        c = np.bincount(y[np.array(topics) == t], minlength=len(ids)); out[t] = {"intent": ids[int(c.argmax())], "share": r4(c.max() / c.sum()), "size": int(c.sum())}
    return out

def npmi(words, k=5):
    """Mean NPMI over pairs of a topic's top-k words, using document co-occurrence in the corpus."""
    toks = [set(w for w in CountVectorizer().build_analyzer()(d)) for d in docs]; N = len(toks); vals = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = words[i], words[j]
            pa = sum(a in t for t in toks) / N; pb = sum(b in t for t in toks) / N; pab = sum(a in t and b in t for t in toks) / N
            vals.append(-1.0 if pab == 0 else (np.log(pab / (pa * pb)) / -np.log(pab) if pab < 1 else 1.0))
    return float(np.mean(vals))

def topic_words(model, n=10):
    return {int(t): [w for w, _ in model.get_topic(t)[:n]] for t in sorted(set(model.topics_) - {-1})}

def quality(words):
    top = {t: w[:5] for t, w in words.items()}
    allw = [w for ws in top.values() for w in ws]
    return {"npmi": r4(np.mean([npmi(w) for w in top.values()])), "diversity": r4(len(set(allw)) / len(allw))}

class RecordingMMR(MaximalMarginalRelevance):
    """BERTopic's own MMR, keeping each topic's candidate words and their similarities for the lesson 7 exercise."""
    inputs = {}
    def extract_topics(self, topic_model, documents, c_tf_idf, topics):
        for t, tw in topics.items():
            if t == -1:
                continue
            words = [w for w, _ in tw]
            W = topic_model._extract_embeddings(words, method="word", verbose=False)
            T = topic_model._extract_embeddings(" ".join(words), method="word", verbose=False).reshape(-1)
            Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
            RecordingMMR.inputs[int(t)] = {"words": words, "topic_sim": np.round(Wn @ (T / np.linalg.norm(T)), 5).tolist(), "word_sim": np.round(Wn @ Wn.T, 5).tolist()}
        return super().extract_topics(topic_model, documents, c_tf_idf, topics)

reps = {}
for name, kw in {
    "raw": {"vectorizer_model": CountVectorizer()},
    "stopwords": {"vectorizer_model": CountVectorizer(stop_words="english")},
    "keybert": {"vectorizer_model": CountVectorizer(stop_words="english"), "representation_model": KeyBERTInspired()},
    "mmr": {"vectorizer_model": CountVectorizer(stop_words="english"), "representation_model": RecordingMMR(diversity=0.3)},
}.items():
    m = make(**kw); topics, _ = m.fit_transform(docs, E["minilm"])
    w = topic_words(m); reps[name] = {"words": w, **quality(w)}
    if name == "stopwords":
        BASE, base_topics = m, list(topics)
log("bertopic reps done")
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
R["mmr_inputs"] = RecordingMMR.inputs
R["stop_words"] = sorted(ENGLISH_STOP_WORDS)

R["topics"] = {
    "assign": base_topics, "score": score(np.array(base_topics)), "majority": majority(base_topics), "representations": reps,
    "representative_docs": {int(t): BASE.get_representative_docs(t) for t in sorted(set(base_topics) - {-1})},
    # the c-TF-IDF weights behind the top words, so the browser implementation can be checked against BERTopic's
    "ctfidf_top": {int(t): [[w, r4(s)] for w, s in BASE.get_topic(t)[:10]] for t in sorted(set(base_topics) - {-1})},
}
# our own c-TF-IDF in plain numpy, to show it equals BERTopic's
cv = CountVectorizer(stop_words="english"); counts = {}
cls = sorted(set(base_topics))
joined = [" ".join(d for d, t in zip(docs, base_topics) if t == c) for c in cls]
M = cv.fit_transform(joined).toarray().astype(float)
# BERTopic: counts L1-normalised per class, then idf = log(1 + avg / f_t) with avg = int(mean words per class)
tfm = M / M.sum(axis=1, keepdims=True); avg = int(M.sum(axis=1).mean()); idf = np.log(1 + avg / M.sum(axis=0)); W = tfm * idf
vocab = list(cv.get_feature_names_out())
# compare weights, not word order: words with equal weight may come out in either order
R["topics"]["ctfidf_numpy_max_error"] = float(max(abs(W[cls.index(t), vocab.index(w)] - s) for t in cls if t != -1 for w, s in BASE.get_topic(t)[:10]))

# outliers: reassign with each strategy and score
R["outliers"] = {}
for name, kw in {"default": {}, "leaf5": {"mcs": 5, "method": "leaf"}}.items():
    m = make(vectorizer_model=CountVectorizer(stop_words="english"), **kw); tp, _ = m.fit_transform(docs, E["minilm"])
    red = {}
    for strat in ("c-tf-idf", "embeddings", "distributions"):
        try:
            new = m.reduce_outliers(docs, tp, strategy=strat, **({"embeddings": E["minilm"]} if strat == "embeddings" else {}))
            red[strat] = score(np.array(new))
            if name == "default":  # the reassigned labels themselves, for the lesson 9 exercise
                red[strat]["labels"] = [int(t) for t in new]
        except Exception as e:  # noqa: BLE001
            red[strat] = {"error": str(e)[:200]}
    R["outliers"][name] = {"before": score(np.array(tp)), "after": red}

# new queries: assign each to a fitted topic, score by the topic's majority intent
new_topics, _ = BASE.transform(fresh, Enew["minilm"])
maj = majority(base_topics)
hit = [maj.get(t, {}).get("intent") == ids[yy] for t, yy in zip(new_topics, y_new)]
R["fresh"] = {"assigned": [int(t) for t in new_topics], "outlier_share": r4(np.mean(np.array(new_topics) == -1)), "majority_match": r4(np.mean(hit)),
              "majority_match_assigned": r4(np.mean([h for h, t in zip(hit, new_topics) if t != -1]))}

# the whole pipeline over seeds (lesson 9)
R["seeds"] = []
for s in SEEDS:
    m = make(seed=s, vectorizer_model=CountVectorizer(stop_words="english")); tp, _ = m.fit_transform(docs, E["minilm"])
    R["seeds"].append({"seed": s, **score(np.array(tp)), **quality(topic_words(m))})

# swap one block at a time, over the same five seeds (lesson 9): embedder, reduction, clustering
from bertopic.dimensionality import BaseDimensionalityReduction
def fresh_score(m, enew):
    nt, _ = m.transform(fresh, enew); mj = majority(list(m.topics_)); nt = np.array(nt)
    return {"fresh_match": r4(np.mean([mj.get(int(t), {}).get("intent") == ids[yy] for t, yy in zip(nt, y_new)])), "fresh_noise": r4(np.mean(nt == -1))}
SWAPS = {
    "default": lambda s: ("minilm", {}),
    "bge_small": lambda s: ("bge_small", {}),
    "mpnet": lambda s: ("mpnet", {}),
    "kmeans18": lambda s: ("minilm", {"hdbscan_model": KMeans(n_clusters=18, random_state=s)}),
    "pca5": lambda s: ("minilm", {"umap_model": PCA(n_components=5, random_state=s)}),
    "no_reduction": lambda s: ("minilm", {"umap_model": BaseDimensionalityReduction()}),
}
R["pipeline_swaps"] = {}
for name, cfg in SWAPS.items():
    rows = []
    for s in SEEDS:
        emb, kw = cfg(s)
        m = make(seed=s, vectorizer_model=CountVectorizer(stop_words="english"), **kw)
        tp, _ = m.fit_transform(docs, E[emb])
        rows.append({"seed": s, **score(np.array(tp)), **quality(topic_words(m)), **fresh_score(m, Enew[emb])})
    R["pipeline_swaps"][name] = {"rows": rows, "summary": mean_sd(rows, ("ari", "ami", "purity", "noise", "clusters", "npmi", "fresh_match", "fresh_noise"))}
    log("swap", name, R["pipeline_swaps"][name]["summary"]["ari"])
log("bertopic done")

# ---------------------------------------------------------------- Flan-T5 names (lesson 8): a small model, for contrast with gemma4
tok = AutoTokenizer.from_pretrained("google/flan-t5-base"); f5 = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").eval()
FLAN = "These customer messages to a bank were grouped together:\n{docs}\nTheir keywords are: {kw}.\nWhat is this group about? Answer in 2 to 4 words."
names = {}
for t, rd in R["topics"]["representative_docs"].items():
    p = FLAN.format(docs="\n".join(f"- {d}" for d in rd[:4]), kw=", ".join(reps["stopwords"]["words"][t][:8]))
    with torch.no_grad():
        out = f5.generate(**tok(p, return_tensors="pt"), max_new_tokens=12, do_sample=False)
    names[t] = tok.decode(out[0], skip_special_tokens=True).strip()
R["flan_names"] = {"model": "google/flan-t5-base", "prompt": FLAN, "names": names}
log("flan done")

# ---------------------------------------------------------------- browser data
Z2 = umap_fit(n_components=2, min_dist=0.1)
Zall = np.concatenate([E["minilm"], Enew["minilm"]]); scale = float(np.abs(Zall).max()); q = np.round(Zall / scale * 127).astype(np.int8)
R["vectors"] = {"model": MODELS["minilm"], "dim": 384, "scale": scale / 127, "int8_b64": base64.b64encode(q.tobytes()).decode(), "max_error": float(np.abs(q * scale / 127 - Zall).max())}
# umap-learn's own graph on the stored (int8) vectors, as the reference for the lesson 5 exercises.
Vq = q[: len(docs)].astype(np.float64) * (scale / 127)
mq = umap.UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42).fit(Vq)
R["umap_graph"] = {"sigma": np.round(mq._sigmas, 6).tolist(), "rho": np.round(mq._rhos, 6).tolist(), "sum": r4(mq.graph_.sum()),
                   "trust_umap5": r4(trustworthiness(Vq, np.round(Z5, 3), n_neighbors=10, metric="cosine")),
                   "trust_layout2d": r4(trustworthiness(Vq, np.round(Z2, 3), n_neighbors=10, metric="cosine"))}
# HDBSCAN on the stored 384-D vectors themselves (no UMAP), for lesson 6's outliers-before-and-after table.
hraw = hdbscan.HDBSCAN(min_cluster_size=10).fit(Vq)
R["hdbscan_raw"] = {"labels": hraw.labels_.tolist(), "glosh": np.round(hraw.outlier_scores_, 4).tolist()}
R["layout2d"] = np.round(Z2, 3).tolist()
R["umap5"] = np.round(Z5, 3).tolist()
print(json.dumps(R, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o) if isinstance(o, np.integer) else str(o)))
log("total", round(time.time() - t0, 1), "s")
