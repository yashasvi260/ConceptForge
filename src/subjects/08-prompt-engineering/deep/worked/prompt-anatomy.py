# Worked example for "prompt-anatomy": the same conversations through each model's official chat template, Module 06's
# classification prompts split into their parts, and what each prompt cost when it ran through Ollama.
import json
import numpy as np
D = DATA["m08"]
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"
cases = {m: {c["id"]: c for c in D["templates"]["models"][m]["cases"]} for m in (G, Q)}

def cell(m, cid):
    c = cases[m].get(cid)
    return "—" if c is None else f'{len(c["tokens"])} ({len(c["tokens"]) - sum(c["content_tokens"])})'
conv = [[cases[G][cid]["label"], cell(G, cid), cell(Q, cid)] for cid in cases[G]]

PARTS = ["instruction", "categories", "format", "examples", "message", "output indicator", "template"]
M = D["m06"]
parts = []
for m in (G, Q):
    for kind in M["prompts"]:
        a = D["anatomy"][m][kind]
        rows = a["rows_if_varying"] or [dict(a["fixed"], message=n) for n in a["message"]]
        mean = {p: np.mean([r.get(p, 0) for r in rows]) for p in PARTS}
        same = sum(t == pt for t, pt in zip(a["total"], M["runs"][m][kind]["pt"]))
        parts.append([m, kind] + [("—" if p == "examples" and p not in a["fixed"] else round(float(mean[p]), 2)) for p in PARTS]
                     + [round(float(np.mean(a["total"])), 2), f"{same} of {len(a['total'])}"])

def pct(x):
    """One decimal, halves rounded up, as the labs' JavaScript does (Python's format rounds 88.25 to 88.2)."""
    return f"{np.floor(x * 1000 + 0.5) / 10:.1f}%"

LETTERS = "ABCDEFGHIJ"
def predict(kind, out):
    if out == "":
        return -1
    if kind in ("letters", "fewshot"):
        return LETTERS.find(out.rstrip(". \n\t")) if out.rstrip(". \n\t") else -1
    return M["labels"].index(out.lower()) if out.lower() in M["labels"] else -1
cost = []
for m in (G, Q):
    for kind in M["prompts"]:
        r = M["runs"][m][kind]; a = D["anatomy"][m][kind]
        outside = np.mean([1 - n / t for n, t in zip(a["message"], a["total"])])
        acc = np.mean([predict(kind, o) == y for o, y in zip(r["out"], M["test"]["y"])])
        cost.append([m, kind, round(float(np.mean(r["pt"])), 1), round(float(np.mean(r["et"])), 2), pct(outside),
                     float(np.median(r["ms"])), pct(acc)])

print(json.dumps({"One conversation, two templates: tokens in total (of which the template added)": conv,
                  "Module 06's four prompts, part by part (tokens; message and total are means over 400 test queries)": parts,
                  "What each prompt cost on Ollama (400 test queries)": cost}))
