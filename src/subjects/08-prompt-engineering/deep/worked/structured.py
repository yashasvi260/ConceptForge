# Worked example for "structured": the 8-ticket extraction recordings (Ollama 0.40.18; 16 prompt combinations × 8 tickets
# × 4 samples per model, sample 0 at temperature 0, samples 1–3 at 0.8). Combinations are grouped by whether they ask
# for reasoning first and whether they pass the JSON schema as Ollama's format; each group holds 32 runs × 4 samples.
# No model was run for this lesson.
import json
import math
import re
E = DATA["m08"]["extraction"]
T = E["task"]
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"
CATS = T["schema"]["properties"]["category"]["enum"]
GOLD = [t["gold"] for t in T["tickets"]]

def strict(o):
    try:
        return json.loads(o)
    except ValueError:
        return None

def unfenced(o):
    return strict(re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", o.strip(), flags=re.I)))

def last_block(o):
    """The fence-stripped output if it parses, else the last balanced {...} block."""
    x = unfenced(o)
    if x is not None:
        return x
    end, depth = o.rfind("}"), 0
    for i in range(end, -1, -1):
        depth += {"}": 1, "{": -1}.get(o[i], 0)
        if o[i] == "{" and depth == 0:
            return strict(o[i:end + 1])
    return None

def problem(x):
    """The first way x breaks the schema, or None."""
    if not isinstance(x, dict):
        return "no JSON object"
    for k in ("category", "amount", "currency", "urgent"):
        if k not in x:
            return "a field is missing"
    if x["category"] not in CATS:
        return "category not in the list"
    if x["amount"] is not None and (type(x["amount"]) not in (int, float)):
        return "amount is not a number"
    if x["currency"] is not None and not isinstance(x["currency"], str):
        return "currency is not a string"
    if not isinstance(x["urgent"], bool):
        return "urgent is not true or false"
    return None

def right(x, g):
    return 0 if problem(x) else sum([x["category"] == g["category"],
        x["amount"] == g["amount"] if x["amount"] is None or g["amount"] is None else abs(x["amount"] - g["amount"]) < 0.01,
        (x["currency"].upper() if x["currency"] else None) == g["currency"], x["urgent"] == g["urgent"]])

GROUPS = [("direct", "c0s0"), ("reasoning first", "c1s0"), ("direct, schema", "c0s1"), ("reasoning first, schema", "c1s1")]

def group(model, tail):
    """(output, ticket index, sample, output tokens) for every run of the group."""
    return [(r["out"][i], i // 4, i % 4, r["et"][i]) for c, r in E["runs"][model].items() if c.endswith(tail) for i in range(32)]

ladder, broke, valid = [], [], []
for m in (G, Q):
    for name, tail in GROUPS:
        runs = group(m, tail)
        ladder.append([m, name, len(runs), sum(strict(o) is not None for o, *_ in runs), sum(unfenced(o) is not None for o, *_ in runs),
                       sum(last_block(o) is not None for o, *_ in runs), sum(problem(last_block(o)) is None for o, *_ in runs)])
        t0 = [(o, t) for o, t, s, _ in runs if s == 0]
        valid.append([m, name, sum(right(last_block(o), GOLD[t]) for o, t in t0), sum(right(last_block(o), GOLD[t]) for o, t, *_ in runs),
                      round(sum(e for *_, e in runs) / len(runs))])
reasons = {}
for name, tail in GROUPS[:2]:
    for o, *_ in group(Q, tail):
        p = problem(last_block(o))
        if p:
            reasons.setdefault(p, {}).setdefault(name, 0)
            reasons[p][name] += 1
broke = [[p, c.get("direct", 0), c.get("reasoning first", 0)] for p, c in sorted(reasons.items(), key=lambda x: -sum(x[1].values()))]

# Where the schema overrode the model: temperature-0 steps whose written token isn't the model's own top choice
P = lambda lp: "<0.001" if math.exp(lp) < 0.0005 else f"{math.exp(lp):.3f}"
NAMES = {"r0f0c0s1": "direct", "r0f1c0s1": "direct, 2 examples", "r0f0c1s1": "reasoning first"}
first, later = [], []
for m in (G, Q):
    for combo, name in NAMES.items():
        runs = [(k.split(":")[1], st) for k, st in E["steps"][m].items() if k.startswith(combo)]
        top = [st[0][2][0] for _, st in runs if st[0][0] != st[0][2][0][0]]
        span = lambda lps: "–".join(dict.fromkeys([P(min(lps)), P(max(lps))]))
        first.append([m, name, len(runs), len(top), " / ".join(sorted({repr(t) for t, _ in top})), span([lp for _, lp in top]),
                      " / ".join(sorted({repr(st[0][0]) for _, st in runs})), span([st[0][1] for _, st in runs])])
        for ticket, st in runs:
            text = st[0][0]
            for i, (tok, lp, top5) in enumerate(st[1:], 2):
                if tok != top5[0][0]:
                    later.append([m, name, ticket, i, repr(text[-22:]), f"{top5[0][0]!r} {P(top5[0][1])}", f"{tok!r} {P(lp)}"])
                text += tok

print(json.dumps({
    "Reading 128 answers per prompt group, without and with the schema (16 prompts × 8 tickets × 4 samples per model)": ladder,
    "What broke the schema in qwen2.5-coder:1.5b's answers without it (128 answers per group)": broke,
    "The first token: the model's own top choice and what the schema let through (temperature 0, no system message)": first,
    "Overrides after the first token, with the model's own probabilities": later,
    "Valid is not right: fields matching the ticket's answer (8 tickets × 4 fields per prompt)": valid,
}))
