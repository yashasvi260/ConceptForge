# Worked example for "What confidence means": calibration of three real classifiers before and after temperature scaling.
import json
import numpy as np
D = DATA["m06"]
Y = {s: np.array(D["y"][s]) for s in ("val", "test")}
def sm(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def ece(p, y, b=10):
    c, ok = p.max(1), p.argmax(1) == y; k = np.minimum((c * b).astype(int), b - 1)
    return sum((k == i).mean() * abs(ok[k == i].mean() - c[k == i].mean()) for i in range(b) if (k == i).any())
def fill(lp): return np.array([[min(x for x in r if x is not None) if v is None else v for v in r] for r in lp])
def nll(p, y): return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
sources = {"MiniLM + head": {s: np.log(np.clip(D["minilm"][s + "_probs"], 1e-6, 1)) for s in Y}}
for m in D["llm"]:
    sources[m + ", letters"] = {s: fill(D["llm"][m]["letters/" + s]["lp"]) for s in Y}
rows, bins = [], []
for name, z in sources.items():
    T = min(np.geomspace(0.2, 20, 400), key=lambda t: nll(sm(z["val"] / t), Y["val"]))
    a, b = sm(z["test"]), sm(z["test"] / T)
    rows.append([name, round(float((a.argmax(1) == Y["test"]).mean()), 3), round(float(a.max(1).mean()), 3), round(float(ece(a, Y["test"])), 3), round(float(T), 2), round(float(b.max(1).mean()), 3), round(float(ece(b, Y["test"])), 3)])
g = sm(sources["gemma4:12b, letters"]["test"]); c, ok = g.max(1), g.argmax(1) == Y["test"]
for lo, hi in ((0, .9), (.9, .99), (.99, .999), (.999, 1.01)):
    m = (c >= lo) & (c < hi); bins.append([f"{lo} to {min(hi, 1)}", int(m.sum()), round(float(c[m].mean()), 4), round(float(ok[m].mean()), 4)])
print(json.dumps({"Confidence against accuracy on the test split": rows, "gemma4:12b's answers by confidence": bins}))
