# Dense retrieval on ALL of SQuAD 2.0 dev with sentence-transformers: the lesson's model (all-MiniLM-L6-v2, which
# reads at most 256 word pieces) and bge-small-en-v1.5 (512), a small model trained for retrieval, with and without
# the query instruction its model card recommends. Each answerable question searches every paragraph by cosine.
import json, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
data = json.load(urllib.request.urlopen(URL))["data"]
docs, questions, gold = [], [], []
for a in data:
    for p in a["paragraphs"]:
        docs.append(p["context"])
        for q in p["qas"]:
            if not q["is_impossible"]:
                questions.append(q["question"])
                gold.append(len(docs) - 1)
gold = np.array(gold)
print(len(docs), "paragraphs,", len(questions), "answerable questions")

BGE_QUERY = "Represent this sentence for searching relevant passages: "
for label, name, prompt in [("all-MiniLM-L6-v2            ", "sentence-transformers/all-MiniLM-L6-v2", None),
                            ("bge-small-en-v1.5           ", "BAAI/bge-small-en-v1.5", None),
                            ("bge-small-en-v1.5 + instruct", "BAAI/bge-small-en-v1.5", BGE_QUERY)]:
    model = SentenceTransformer(name, device="cpu")
    D = model.encode(docs, batch_size=64, normalize_embeddings=True)
    Q = model.encode(questions, batch_size=64, normalize_embeddings=True, prompt=prompt)
    S = Q @ D.T
    g = S[np.arange(len(gold)), gold]
    ranks = 1 + (S > g[:, None]).sum(1)  # ties counted in the gold's favour
    print(f"{label}  max {model.max_seq_length}  hit@1 {np.mean(ranks == 1):.3f}  recall@10 {np.mean(ranks <= 10):.3f}  MRR {np.mean(1 / ranks):.3f}")
