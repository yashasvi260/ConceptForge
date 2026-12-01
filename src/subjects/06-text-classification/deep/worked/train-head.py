# Worked example for "Training the head": the C sweeps and the label budget, from scripts/record-m06-encoders.py.
import json
D = DATA["m06"]
sweep = [[a["C"], a["train"], a["val"], a["test"], t["train"], t["val"], t["test"]] for a, t in zip(D["minilm"]["sweep"], D["tfidf"]["sweep"])]
budget = [[r["n"], r["n"] * 10, r["minilm"]["mean"], f"{r['minilm']['min']}–{r['minilm']['max']}", r["tfidf"]["mean"]] for r in D["budget"]]
print(json.dumps({"The regularisation sweep, 400 training queries": sweep, "Accuracy against labelled queries per class": budget}))
