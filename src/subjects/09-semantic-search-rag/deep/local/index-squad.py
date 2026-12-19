# Exact search against two approximate indexes in faiss, over every paragraph of SQuAD 2.0 (train and dev), embedded
# with the lesson's model. Recall@10 is measured against exact search, not against SQuAD's answers. Cost is counted
# two ways: similarities computed per question (the same on any machine) and milliseconds per question on one thread
# (depends on yours).
import json, time, urllib.request
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
paras, questions, gold = [], [], []
for split in ["train-v2.0.json", "dev-v2.0.json"]:
    for a in json.load(urllib.request.urlopen(BASE + split))["data"]:
        for p in a["paragraphs"]:
            paras.append(p["context"])
            for q in p["qas"] if split.startswith("dev") else []:
                if not q["is_impossible"]:
                    questions.append(q["question"])
                    gold.append(len(paras) - 1)
gold = np.array(gold)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
X = model.encode(paras, batch_size=128, normalize_embeddings=True).astype("float32")
Q = model.encode(questions, batch_size=128, normalize_embeddings=True).astype("float32")
n, d = X.shape
print(f"{n} paragraphs x {d} dims = {X.nbytes / 2**20:.1f} MiB as float32; {len(Q)} dev questions")
faiss.omp_set_num_threads(1)
K = 10

def measure(index, stats=None, extra=0):
    """Search all questions: (similarities per question, ms per question, top-10 ids)."""
    if stats is not None:
        stats.reset()
    t = time.perf_counter()
    _, ids = index.search(Q, K)
    ms = (time.perf_counter() - t) * 1000 / len(Q)
    per_q = n if stats is None else stats.ndis / len(Q) + extra
    return per_q, ms, ids

flat = faiss.IndexFlatIP(d)
flat.add(X)
per_q, ms, exact = measure(flat)
size = lambda index: faiss.serialize_index(index).nbytes / 2**20

def report(label, per_q, ms, ids, mib):
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(ids, exact)])
    hit = np.mean([g in row for g, row in zip(gold, ids)])
    print(f"{label:<26} {per_q:>9.0f} {ms:>7.2f} {recall:>9.3f} {hit:>9.3f} {mib:>7.1f}")

print(f"{'index':<26} {'sims/q':>9} {'ms/q':>7} {'recall@10':>9} {'gold@10':>9} {'MiB':>7}")
report("exact (IndexFlatIP)", per_q, ms, exact, size(flat))
for M in [16, 32]:
    hnsw = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 40
    t = time.perf_counter()
    hnsw.add(X)
    print(f"HNSW M={M}: built in {time.perf_counter() - t:.1f} s")
    for ef in [16, 32, 64, 128]:
        hnsw.hnsw.efSearch = ef
        report(f"HNSW M={M}, efSearch={ef}", *measure(hnsw, faiss.cvar.hnsw_stats), size(hnsw))
nlist = 128
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
ivf.train(X)
ivf.add(X)
for nprobe in [1, 4, 16]:
    ivf.nprobe = nprobe
    # ndis counts the vectors in the probed lists; add the 128 centroids compared first
    report(f"IVF {nlist} lists, nprobe={nprobe}", *measure(ivf, faiss.cvar.indexIVF_stats, nlist), size(ivf))
