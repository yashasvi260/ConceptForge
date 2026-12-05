# Worked example for "llm-names": the recorded gemma4:12b names (three prompts) and Flan-T5's beside each topic's
# majority intent; how often each description is closest to its own intent (recorded similarities, two judges);
# and the representative documents of one topic, scored here as in the exercise.
import json, re
import numpy as np
D = DATA["m07"]
T = D["topics"]; maj = T["majority"]; N = D["names"]["byTopic"]; F = D["flan_names"]["names"]; S = D["name_sims"]
order = sorted(maj, key=int)
names = [[f'{maj[t]["intent"]} ({maj[t]["share"] * 100:.0f}%)', N[t]["keywords"], N[t]["docs"], N[t]["both"], F[t].strip()] for t in order]

def summary(M):
    M = np.asarray(M); r = (M > np.diag(M)[:, None]).sum(axis=1) + 1
    return int((r == 1).sum()), round(float(r.mean()), 2)
judged = []
for s, label in (("ctfidf5", "c-TF-IDF top 5 words"), ("keybert5", "KeyBERTInspired top 5 words"), ("gemma_keywords", "gemma4:12b, keywords only"),
                 ("gemma_docs", "gemma4:12b, documents only"), ("gemma_both", "gemma4:12b, keywords and documents"), ("flan", "Flan-T5-base, keywords and documents")):
    a, b = summary(S["judges"]["minilm"]["sims"][s]), summary(S["judges"]["bge_small"]["sims"][s])
    judged.append([label, f"{a[0]} of 18", a[1], f"{b[0]} of 18", b[1]])

stop = set(D["stop_words"]); texts = D["texts"]; assign = np.array(T["assign"])
tok = lambda s: [w for w in re.findall(r"\b\w\w+\b", s.lower()) if w not in stop]
vocab = sorted({w for d in texts for w in tok(d)}); col = {w: j for j, w in enumerate(vocab)}
X = np.zeros((len(texts), len(vocab)))
for i, d in enumerate(texts):
    for w in tok(d):
        X[i, col[w]] += 1
classes = sorted(set(assign.tolist())); C = np.array([X[assign == c].sum(axis=0) for c in classes])
idf = np.log(1 + int(C.sum(axis=1).mean()) / C.sum(axis=0))
t = 6; w = C[classes.index(t)] * idf
idx = [i for i in range(len(texts)) if assign[i] == t]
sim = {i: float(X[i] * idf @ w / (np.linalg.norm(X[i] * idf) * np.linalg.norm(w))) for i in idx}
chosen = set(T["representative_docs"][str(t)])
top = [[texts[i], round(sim[i], 4), "yes" if texts[i] in chosen else "no"] for i in sorted(idx, key=lambda i: -sim[i])[:6]]
print(json.dumps({"Names for every topic: gemma4:12b from three prompts, and Flan-T5-base": names,
                  "Which description is closest to its own intent's name (of 18 intents)": judged,
                  f'Topic {t} ({maj[str(t)]["intent"]}): its most representative documents by c-TF-IDF similarity': top}))
