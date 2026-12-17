# BM25 from a library (bm25s, Lucene's variant) on ALL of SQuAD 2.0 dev, with the lesson's tokeniser and stop list.
# Each question's distinct words are the query. Compare the defaults with no length normalisation (b = 0) and with
# the classic Robertson idf, which can go negative for words in more than half the paragraphs.
import json, re, urllib.request
import bm25s, numpy as np

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
data = json.load(urllib.request.urlopen(URL))["data"]
STOP = set("a an the of in on at to for from by with and or is are was were be been do does did what which who whom whose when where why how that this these those it its as than into".split())
tokens = lambda t: [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]
docs, questions = [], []
for a in data:
    for p in a["paragraphs"]:
        docs.append(tokens(p["context"]))
        questions += [(sorted(set(tokens(q["question"]))), len(docs) - 1) for q in p["qas"] if not q["is_impossible"]]

print(len(docs), "paragraphs,", len(questions), "answerable questions")
for label, kw in [("lucene k1=1.2 b=0.75", dict(k1=1.2, b=0.75)), ("lucene k1=1.2 b=0   ", dict(k1=1.2, b=0.0)),
                  ("robertson idf       ", dict(k1=1.2, b=0.75, method="robertson"))]:
    model = bm25s.BM25(**kw)
    model.index(docs, show_progress=False)
    ranks = []
    for q, gold in questions:
        s = model.get_scores(q) if q else np.zeros(len(docs))
        ranks.append(1 + int((s > s[gold]).sum()))  # ties counted in the gold's favour
    ranks = np.array(ranks)
    print(f"{label}  hit@1 {np.mean(ranks == 1):.3f}  recall@10 {np.mean(ranks <= 10):.3f}  MRR {np.mean(1 / ranks):.3f}")
