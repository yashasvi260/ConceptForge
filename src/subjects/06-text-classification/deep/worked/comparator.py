# Worked example for "Comparing methods": paired comparisons, and a cascade whose threshold is chosen on validation.
import json
from math import comb
import numpy as np
D = DATA["m06"]
Y = {s: np.array(D["y"][s]) for s in ("val", "test")}
P = {s: np.array(D["minilm"][s + "_probs"]) for s in Y}
g = {s: np.array(D["llm"]["gemma4:12b"]["letters/" + s]["pred"]) for s in Y}
y = Y["test"]
M = {"MiniLM + head": P["test"].argmax(1), "mpnet + head": np.array(D["mpnet"]["pred"]), "TF-IDF": np.array(D["tfidf"]["pred"]), "BERT-Banking77": np.array(D["bert"]["pred"]), "gemma4:12b": g["test"]}
def row(a, b):
    x = int(((M[a] == y) & (M[b] != y)).sum()); z = int(((M[a] != y) & (M[b] == y)).sum()); n = x + z
    return [f"{a} vs {b}", round(float((M[a] == y).mean()), 4), round(float((M[b] == y).mean()), 4), x, z, round(min(1.0, 2 * sum(comb(n, i) for i in range(min(x, z) + 1)) / 2 ** n), 4)]
pairs = [row("MiniLM + head", "TF-IDF"), row("MiniLM + head", "gemma4:12b"), row("mpnet + head", "MiniLM + head"), row("BERT-Banking77", "mpnet + head"), row("BERT-Banking77", "MiniLM + head")]
cas = []
for t in (0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01):
    r = [t]
    for s in ("val", "test"):
        k = P[s].max(1) >= t
        r += [round(float((~k).mean()), 3), round(float((np.where(k, P[s].argmax(1), g[s]) == Y[s]).mean()), 4)]
    cas.append(r)
print(json.dumps({"Who beats whom, query by query (test split)": pairs, "Head first, gemma4 below a threshold": cas}))
