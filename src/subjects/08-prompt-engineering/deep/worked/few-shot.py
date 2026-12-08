# Worked example for "few-shot": Module 06's letters and few-shot prompts, recorded from Ollama at temperature 0 on
# 400 test queries, compared query by query; then which training queries each way of choosing examples would give
# every test query, by MiniLM similarity. No model was run for this lesson.
import base64
import json
import math
import re
from collections import Counter
import numpy as np
M = DATA["m08"]["m06"]
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"
L = M["labels"]
Y = M["test"]["y"]
YTR = np.array(M["train"]["y"])
LETTERS = "ABCDEFGHIJ"

def letter(out):
    """Module 06's parsing: a letter, trailing dots and spaces ignored; -1 if not a letter."""
    s = re.sub(r"[.\s]+$", "", out)
    return LETTERS.index(s) if s and s in LETTERS else -1

def answers(model, kind):
    return [letter(o) for o in M["runs"][model][kind]["out"]]

# 1. letters vs few-shot, query by query
effect = []
for m in (G, Q):
    a, b = answers(m, "letters"), answers(m, "fewshot")
    effect.append([m, sum(x == t for x, t in zip(a, Y)), sum(x == t for x, t in zip(b, Y)), sum(x != y for x, y in zip(a, b)),
                   sum(x != t and y == t for x, y, t in zip(a, b, Y)), sum(x == t and y != t for x, y, t in zip(a, b, Y)),
                   DATA["m08"]["anatomy"][m]["fewshot"]["fixed"]["examples"]])

# 2. how often each letter was answered
counts = {(m, k): Counter(answers(m, k)) for m in (G, Q) for k in ("letters", "fewshot")}
letters = [[LETTERS[i], L[i]] + [counts[(m, k)][i] for m in (G, Q) for k in ("letters", "fewshot")] for i in range(10)]

# 3. which examples each query would get
V = M["vectors"]
X = np.frombuffer(base64.b64decode(V["int8_b64"]), dtype=np.int8).reshape(-1, V["dim"]) * V["scale"]
X = X / np.linalg.norm(X, axis=1, keepdims=True)
S = X[400:] @ X[:400].T
order = np.argsort(-S, axis=1, kind="stable")

def vote(labels):
    c = Counter(labels)
    best = max(c.values())
    return next(l for l in labels if c[l] == best)

def stats(name, chosen):
    labels = [[int(YTR[j]) for j in row] for row in chosen]
    k = len(labels[0])
    same = sum(l == t for ls, t in zip(labels, Y) for l in ls)
    distinct = sum(len(set(ls)) for ls in labels)
    # rounded half up in integer arithmetic, as the labs' JavaScript does
    return [name, k, sum(t in ls for ls, t in zip(labels, Y)), f"{(same * 1000 + k * 200) // (k * 400) / 10:.1f}%",
            (distinct * 100 + 200) // 400 / 100, sum(vote(ls) == t for ls, t in zip(labels, Y))]

def balanced_nearest(row):
    picked, seen = [], set()
    for j in row:
        if int(YTR[j]) not in seen:
            picked.append(int(j))
            seen.add(int(YTR[j]))
    return picked

few = M["prompts"]["fewshot"]
fixed = [M["train"]["texts"].index(t) for t in re.findall(r"Message: (.*)\nLetter: [A-J]", few)]
select = [stats("Module 06's fixed set, 2 per category", [[j for j in row if j in fixed] for row in order])]
for k in (4, 20):
    p = 1 - math.comb(360, k) / math.comb(400, k)
    select.append([f"random (expected)", k, round(400 * p, 1), "10.0%", round(10 * p, 2), "—"])
for k in (1, 4, 8, 20):
    select.append(stats("nearest", order[:, :k]))
select.append(stats("nearest of each category", [balanced_nearest(row) for row in order]))

print(json.dumps({
    "Twenty examples or none: Module 06's letters and few-shot prompts, query by query (400 test queries)": effect,
    "How often each letter was answered (each is right 40 times)": letters,
    "Examples for each test query, chosen from the 400 training queries (MiniLM similarity, 400 test queries)": select,
}))
