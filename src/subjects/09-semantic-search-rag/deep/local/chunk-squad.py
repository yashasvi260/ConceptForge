# Chunking on ALL of SQuAD 2.0 dev (35 articles) with sentence-transformers and all-MiniLM-L6-v2: each article is one
# long text, cut into fixed word windows (with and without overlap) or kept as SQuAD's paragraphs. A chunk is a hit
# when it contains a whole answer at its position. Reports hit@5 and hits within a 512-word budget.
import json, re, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
data = json.load(urllib.request.urlopen(URL))["data"]
arts, paras, qs = [], [], []  # article texts; paragraph (article, start, end); (question, [(article, start, end)])
for a in data:
    text = ""
    for p in a["paragraphs"]:
        text += "\n" if text else ""
        off = len(text)
        text += p["context"]
        paras.append((len(arts), off, len(text)))
        for q in p["qas"]:
            if not q["is_impossible"]:
                qs.append((q["question"], [(len(arts), off + x["answer_start"], off + x["answer_start"] + len(x["text"])) for x in q["answers"]]))
    arts.append(text)
print(len(arts), "articles,", sum(len(t.split()) for t in arts), "words,", len(qs), "answerable questions")

def fixed(size, overlap):
    out = []
    for i, t in enumerate(arts):
        w = [m.span() for m in re.finditer(r"\S+", t)]
        step = max(1, round(size * (1 - overlap)))
        for s0 in range(0, len(w), step):
            out.append((i, w[s0][0], w[min(s0 + size, len(w)) - 1][1]))
            if s0 + size >= len(w):
                break
    return out

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
Q = model.encode([q for q, _ in qs], batch_size=64, normalize_embeddings=True)
for label, chunks in [("fixed 64, no overlap ", fixed(64, 0)), ("fixed 64, 25% overlap", fixed(64, 0.25)),
                      ("fixed 128, no overlap", fixed(128, 0)), ("fixed 256, no overlap", fixed(256, 0)),
                      ("SQuAD paragraphs     ", paras)]:
    D = model.encode([arts[a][s:e] for a, s, e in chunks], batch_size=64, normalize_embeddings=True)
    lens = np.array([len(arts[a][s:e].split()) for a, s, e in chunks])
    top = np.argsort(-(Q @ D.T), axis=1, kind="stable")[:, :50]
    hit5 = budget = 0
    for (_, spans), order in zip(qs, top):
        hits = [any(c[0] == a and c[1] <= s and e <= c[2] for a, s, e in spans) for c in (chunks[j] for j in order)]
        hit5 += any(hits[:5])
        k = int(np.searchsorted(np.cumsum(lens[order]), 512, side="right"))  # the top chunks that fit in 512 words
        budget += any(hits[:k])
    print(f"{label}  {len(chunks):5d} chunks  hit@5 {hit5 / len(qs):.3f}  hit within 512 words {budget / len(qs):.3f}")
