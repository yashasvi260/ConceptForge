# Hybrid search on ALL of SQuAD 2.0 dev: BM25 (bm25s, the lesson's tokeniser) and dense search (all-MiniLM-L6-v2)
# each return their top 100 paragraphs per question; ranx fuses the two lists by min-max and z-score weighted sums and
# by RRF. The weight is chosen on the first half of the questions and reported on the second, then each fusion is
# tested against BM25 at hit@1 with McNemar's exact test.
import json, re, urllib.request
import bm25s, numpy as np
from ranx import Qrels, Run, evaluate, fuse, optimize_fusion
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
data = json.load(urllib.request.urlopen(URL))["data"]
docs, qids, texts, qrels = [], [], [], {}
for a in data:
    for p in a["paragraphs"]:
        docs.append(p["context"])
        for q in p["qas"]:
            if not q["is_impossible"]:
                qids.append(q["id"]); texts.append(q["question"]); qrels[q["id"]] = {f"p{len(docs) - 1}": 1}
print(len(docs), "paragraphs,", len(qids), "answerable questions")

STOP = set("a an the of in on at to for from by with and or is are was were be been do does did what which who whom whose when where why how that this these those it its as than into".split())
tokens = lambda t: [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]
bm = bm25s.BM25(k1=1.2, b=0.75)
bm.index([tokens(d) for d in docs], show_progress=False)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
D = model.encode(docs, batch_size=64, normalize_embeddings=True)
Q = model.encode(texts, batch_size=64, normalize_embeddings=True)

def top100(scores):
    top = np.argsort(-scores, kind="stable")[:100]
    return {f"p{i}": float(scores[i]) for i in top}
runs = {"bm25": {}, "dense": {}}
for qi, (qid, text) in enumerate(zip(qids, texts)):
    runs["bm25"][qid] = top100(bm.get_scores(sorted(set(tokens(text)))))
    runs["dense"][qid] = top100(D @ Q[qi])

def part(ids):
    keep = set(ids)
    sub = lambda d: {k: v for k, v in d.items() if k in keep}
    return Qrels(sub(qrels)), Run(sub(runs["dense"]), name="dense"), Run(sub(runs["bm25"]), name="bm25")
METRICS = ["hit_rate@1", "hit_rate@10", "mrr"]
show = lambda label, r: print(f"{label:24s}" + "  ".join(f"{m} {v:.3f}" for m, v in evaluate(qrels_all, r, METRICS).items()))
qrels_all, dense, bm25 = part(qids)
fused = {
    "min-max, weights .5/.5": fuse([dense, bm25], norm="min-max", method="wsum", params={"weights": (0.5, 0.5)}),
    "z-score, weights .5/.5": fuse([dense, bm25], norm="zmuv", method="wsum", params={"weights": (0.5, 0.5)}),
    "RRF, k = 60": fuse([dense, bm25], method="rrf", params={"k": 60}),
}
show("BM25", bm25); show("dense", dense)
for label, r in fused.items():
    show(label, r)

half = len(qids) // 2
qa, da, ba = part(qids[:half])
qb, db, bb = part(qids[half:])
for norm in ["min-max", "zmuv"]:
    best = optimize_fusion(qrels=qa, runs=[da, ba], norm=norm, method="wsum", metric="mrr", show_progress=False)
    on_b = evaluate(qb, fuse([db, bb], norm=norm, method="wsum", params=best), "mrr")
    w = tuple(round(float(x), 2) for x in best["weights"])  # (dense, BM25)
    print(f"{norm:8s} weights (dense, BM25) tuned on half A {w}  ->  MRR on half B {on_b:.3f}")
print(f"BM25 alone               MRR on half B {evaluate(qb, bb, 'mrr'):.3f}")

hit1 = lambda r: evaluate(qrels_all, r, "hit_rate@1", return_mean=False)
b1 = hit1(bm25)
for label, r in fused.items():
    f1 = hit1(r)
    a, c = int(((f1 == 1) & (b1 == 0)).sum()), int(((b1 == 1) & (f1 == 0)).sum())
    print(f"{label:24s} vs BM25 at hit@1: {a} gained, {c} lost, exact McNemar p = {binomtest(a, a + c).pvalue:.2g}")
