# Worked example for the mini-project: all methods on one table, and the human-review policy with the recorded head.
import json
import numpy as np
D = DATA["m06"]
yv, y = np.array(D["y"]["val"]), np.array(D["y"]["test"])
def f1(pred):
    pred = np.asarray(pred)
    return round(float(np.mean([2 * ((y == k) & (pred == k)).sum() / max(1, 2 * ((y == k) & (pred == k)).sum() + ((y == k) ^ (pred == k)).sum()) for k in range(10)])), 3)
acc = lambda p: round(float((np.asarray(p) == y).mean()), 4)
Pv, P = np.array(D["minilm"]["val_probs"]), np.array(D["minilm"]["test_probs"])
g = D["llm"]["gemma4:12b"]["letters/test"]; zs = D["zero_shot"]["minilm"]["descriptions"]["pred"]
rows = [["always the most common label", 0, D["majority"], None, None],
        ["zero-shot, MiniLM descriptions", 0, acc(zs), f1(zs), None],
        ["TF-IDF + head", 400, acc(D["tfidf"]["pred"]), f1(D["tfidf"]["pred"]), D["tfidf"]["ms"]],
        ["MiniLM + head", 400, acc(P.argmax(1)), f1(P.argmax(1)), D["minilm"]["ms"]],
        ["gemma4:12b prompt (GPU)", 0, acc(g["pred"]), f1(g["pred"]), g["ms"]],
        ["mpnet + head", 400, acc(D["mpnet"]["pred"]), f1(D["mpnet"]["pred"]), D["mpnet"]["ms"]],
        ["BERT-Banking77", D["totals"]["train"], acc(D["bert"]["pred"]), f1(D["bert"]["pred"]), D["bert"]["ms"]]]
rows = [["-" if c is None else c for c in r] for r in rows]
pol = []
for target in (0.93, 0.95, 0.97, 0.98):
    c, ok = Pv.max(1), Pv.argmax(1) == yv
    good = [t for t in np.unique(c) if ok[c >= t].mean() >= target]
    t = float(min(good)); k = P.max(1) >= t
    pol.append([target, round(t, 3), round(float((c >= t).mean()), 3), round(float(k.mean()), 3), round(float((P.argmax(1) == y)[k].mean()), 4), int((~k).sum())])
print(json.dumps({"Module 06 on one page (400 test queries)": rows, "A threshold chosen on validation, then tested once": pol}))
