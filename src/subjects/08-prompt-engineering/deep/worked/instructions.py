# Worked example for "instructions": Module 06's 400 test queries under prompts that each change one thing, recorded
# from Ollama at temperature 0, plus 201 queries from intents outside the ten categories.
import json
import re
import numpy as np
D = DATA["m08"]
I, M = D["instructions"], D["m06"]
L = M["labels"]
Y = [L[t] for t in M["test"]["y"]]
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"

def pct(x):
    """One decimal, halves rounded up, as the labs' JavaScript does."""
    return f"{np.floor(x * 1000 + 0.5) / 10:.1f}%"

def parse_label(answer, labels, allow_none=False):
    text = answer.lower()
    found = []
    for label in labels + (["none"] if allow_none else []):
        m = re.search(r"(?<![a-z_])" + label.replace("_", "[_ ]") + r"(?![a-z_])", text)
        if m:
            found.append((m.start(), label))
    return min(found)[1] if found else None

def run(model, key):
    return I["runs"][model][key]

def answers(model, key, allow_none=False):
    return [parse_label(o, L, allow_none) for o in run(model, key)["out"]]

def right(pred):
    return sum(p == t for p, t in zip(pred, Y))

ladder = []
for m in (G, Q):
    for kind in ("bare", "names", "descriptions"):
        r = run(m, f"{kind}/test")
        exact = sum(o.strip().lower() == t for o, t in zip(r["out"], Y))
        only = sum(o.strip().lower() in L for o in r["out"])
        ladder.append([m, kind, round(float(np.mean(r["pt"])), 1), only, exact, right(answers(m, f"{kind}/test")),
                       round(float(np.mean(r["et"])), 2)])

ORDERS = ["descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3"]
moved = []
for m in (G, Q):
    base = answers(m, "descriptions/test")
    for kind in ORDERS + ["message-first"]:
        p = answers(m, f"{kind}/test")
        moved.append([m, "original order" if kind == "descriptions" else kind, pct(right(p) / 400),
                      sum(a != b for a, b in zip(base, p)),
                      sum(a != t and b == t for a, b, t in zip(base, p, Y)),
                      sum(a == t and b != t for a, b, t in zip(base, p, Y))])

stable = []
for m in (G, Q):
    runs = [answers(m, f"{k}/test") for k in ORDERS]
    acc = [right(r) / 400 for r in runs]
    per_query = list(zip(*runs))
    stable.append([m, pct(min(acc)), pct(max(acc)),
                   sum(len(set(ps)) == 1 for ps in per_query),
                   sum(all(p == t for p in ps) for ps, t in zip(per_query, Y)),
                   sum(any(p == t for p in ps) for ps, t in zip(per_query, Y))])

guard = []
for m in (G, Q):
    base = answers(m, "descriptions/test")
    for kind in ("descriptions", "guard"):
        p = answers(m, f"{kind}/test", allow_none=True)
        o = answers(m, f"{kind}/oos", allow_none=True)
        guard.append([m, kind, pct(right(p) / 400), p.count("none"), sum(a != b for a, b in zip(base, p)),
                      f"{o.count('none')} of {len(o)}", sum(x in L for x in o)])

print(json.dumps({"From vague to specific (400 test queries)": ladder,
                  "The same words in another order (400 test queries; changes against the original order)": moved,
                  "Five label orders, query by query (400 test queries)": stable,
                  "A way out: the none guard (400 in-scope and 201 out-of-scope queries)": guard}))
