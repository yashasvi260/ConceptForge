import json

def paired(a, b):
    """Two lists of right (True) / wrong (False), one per answer, same inputs in the same order."""
    # TODO: right answers in a and in b; gained = wrong in a but right in b; lost = right in a but wrong in b
    return {"a": sum(a), "b": sum(b), "gained": 0, "lost": 0}

def cost(tokens_a, tokens_b):
    """Mean output tokens per answer for a and b, and how many times more b writes."""
    # TODO: the two means, and b's mean divided by a's
    return {"a": 0, "b": 0, "times": 1}

# Given: lesson 5's reading of an answer (its last {...} block) and the four fields scored, 0 if it breaks the schema
E = DATA["extraction"]
CATS, FIELDS = E["task"]["schema"]["properties"]["category"]["enum"], ["category", "amount", "currency", "urgent"]
def last_block(out):
    end, depth = out.rfind("}"), 0
    for i in range(end, -1, -1):
        depth += {"}": 1, "{": -1}.get(out[i], 0)
        if out[i] == "{" and depth == 0:
            try:
                return json.loads(out[i:end + 1])
            except ValueError:
                return None
def fields_right(out, gold):
    x = last_block(out)
    if not (isinstance(x, dict) and all(k in x for k in FIELDS) and x["category"] in CATS and type(x["urgent"]) is bool
            and type(x["amount"]) in (int, float, type(None)) and type(x["currency"]) in (str, type(None))):
        return [False] * 4
    num = x["amount"] == gold["amount"] if None in (x["amount"], gold["amount"]) else abs(x["amount"] - gold["amount"]) < 0.01
    return [x["category"] == gold["category"], num, (x["currency"] or "").upper() == (gold["currency"] or ""), x["urgent"] == gold["urgent"]]

runs, gold = E["runs"]["qwen2.5-coder:1.5b"], [t["gold"] for t in E["task"]["tickets"]]
direct = [fields_right(o, gold[i // 4])[3] for c in sorted(runs) if c.endswith("c0s0") for i, o in enumerate(runs[c]["out"])]
reason = [fields_right(o, gold[i // 4])[3] for c in sorted(runs) if c.endswith("c0s0") for i, o in enumerate(runs[c[:4] + "c1s0"]["out"])]
print("urgent:", paired(direct, reason))
