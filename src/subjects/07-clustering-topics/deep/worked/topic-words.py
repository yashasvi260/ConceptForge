# Worked example for "topic-words": c-TF-IDF computed here for one topic of the recorded default run (as in the
# exercises), the recorded BERTopic representations side by side, and their quality scores (NPMI and diversity
# recorded; "intent named" counted here from the recorded words).
import json, re
import numpy as np
D = DATA["m07"]
T = D["topics"]; R = T["representations"]; maj = T["majority"]
stop = set(D["stop_words"])
tok = lambda s: [t for t in re.findall(r"\b\w\w+\b", s.lower()) if t not in stop]
classes = sorted(set(T["assign"]))
vocab = sorted({w for d in D["texts"] for w in tok(d)}); col = {w: j for j, w in enumerate(vocab)}
C = np.zeros((len(classes), len(vocab)))
for d, t in zip(D["texts"], T["assign"]):
    for w in tok(d):
        C[classes.index(t), col[w]] += 1
tf = C / C.sum(axis=1, keepdims=True); A = int(C.sum(axis=1).mean()); idf = np.log(1 + A / C.sum(axis=0)); W = tf * idf
t = 0; r = classes.index(t)
by_count = list(np.argsort(-C[r], kind="stable"))
anatomy = [[vocab[j], int(C[r, j]), int(C[:, j].sum()), round(float(tf[r, j]), 3), round(float(idf[j]), 3), round(float(W[r, j]), 4), by_count.index(j) + 1]
           for j in np.argsort(-W[r], kind="stable")[:8]]

show = ["0", "4", "7", "13", "14", "15"]
side = [[f'{maj[t]["intent"]} ({maj[t]["share"] * 100:.0f}%)'] + [", ".join(R[k]["words"][t][:5]) for k in ("raw", "stopwords", "keybert", "mmr")] for t in show]

def named(k):
    return sum(any(p in R[k]["words"][t][:5] for p in maj[t]["intent"].split("_")) for t in R[k]["words"])
quality = [[label, R[k]["npmi"], R[k]["diversity"], f'{named(k)} of {len(R[k]["words"])}'] for k, label in
           (("raw", "c-TF-IDF, no stop words"), ("stopwords", "c-TF-IDF, English stop words removed"), ("keybert", "KeyBERTInspired"), ("mmr", "MMR, diversity 0.3"))]
print(json.dumps({f'Inside c-TF-IDF: topic {t} (mostly {maj[str(t)]["intent"]}), its 8 highest-weighted words (A = {A})': anatomy,
                  "Four representations of the same topics (top 5 words each)": side,
                  "Topic quality by representation (top 5 words per topic)": quality}))
