# Worked example for "chaining": the module's two-step chain recorded from gemma4:12b at temperature 0 (Ollama
# 0.40.18), and every extraction answer at temperature 0 (16 prompts × 8 tickets per model) run through the checks
# between the steps. No model was run for this lesson.
import json
import re
from collections import Counter
E = DATA["m08"]["extraction"]
T, CH = E["task"], E["chain"]
TICKETS = T["tickets"]
CATS = T["schema"]["properties"]["category"]["enum"]
FIELDS = ["category", "amount", "currency", "urgent"]
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"

# Reading an answer (lesson 5's last {...} block) into normalised values, or None if it breaks the schema
def last_block(o):
    s = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", o.strip(), flags=re.I))
    try:
        return json.loads(s)
    except ValueError:
        pass
    end, depth = o.rfind("}"), 0
    for i in range(end, -1, -1):
        depth += {"}": 1, "{": -1}.get(o[i], 0)
        if o[i] == "{" and depth == 0:
            try:
                return json.loads(o[i:end + 1])
            except ValueError:
                return None
    return None
def read(o):
    x = last_block(o)
    if not (isinstance(x, dict) and all(k in x for k in FIELDS) and x["category"] in CATS and isinstance(x["urgent"], bool)
            and (x["amount"] is None or type(x["amount"]) in (int, float)) and (x["currency"] is None or isinstance(x["currency"], str))):
        return None
    return (x["category"], x["amount"], x["currency"].upper() if x["currency"] else None, x["urgent"])
TRUTH = [(t["gold"]["category"], t["gold"]["amount"], t["gold"]["currency"], t["gold"]["urgent"]) for t in TICKETS]

# Numbers written in digits or words, and the currencies a text names
SMALL = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
def numbers(text):
    found, total, cur, words = set(), 0, 0, False
    for tok in re.findall(r"\d[\d,]*(?:\.\d+)?|[a-z]+", text.lower()) + [""]:
        if tok in SMALL or tok in TENS:
            cur, words = cur + SMALL.get(tok, 0) + TENS.get(tok, 0), True
        elif words and tok in ("hundred", "thousand", "and"):
            if tok == "hundred": cur *= 100
            if tok == "thousand": total, cur = total + cur * 1000, 0
        else:
            if words: found.add(total + cur)
            total, cur, words = 0, 0, False
            if tok[:1].isdigit(): found.add(float(tok.replace(",", "")))
    return found
CUES = {"GBP": r"£|\bpounds?\b|\bgbp\b", "USD": r"\$|\bdollars?\b|\busd\b", "EUR": r"€|\beuros?\b|\beur\b", "INR": r"₹|\brupees?\b|\binr\b"}
def currencies(text):
    return {c for c, p in CUES.items() if re.search(p, text.lower())}

# The checks between the steps: the answer can be read, and its amount and currency are in the message
def check(message, x):
    if x is None:
        return ["unreadable"]
    _, amount, currency, _ = x
    named, found = currencies(message), []
    if (amount not in numbers(message)) if named else (amount is not None):
        found.append("amount not in the message")
    if (currency not in named) if named else (currency is not None):
        found.append("currency not in the message")
    return found
# The checks on the reply: it repeats the amount, adds no number of its own, and is two sentences long
def reply_check(reply, message, x):
    found = []
    if x[1] is not None and x[1] not in numbers(reply):
        found.append("amount missing")
    if numbers(reply) - numbers(message):
        found.append("a number not in the message")
    if len([s for s in re.split(r"(?<=[.!?])\s+", reply.strip()) if s]) != 2:
        found.append("not two sentences")
    return found

# Table 1: the chain, ticket by ticket
table1 = []
for i, t in enumerate(TICKETS):
    out = E["runs"][G]["r1f1c0s1"]["out"][i * 4]
    x = read(out)
    rebuilt = T["chain"]["step2"].replace("{ticket}", t["text"]).replace("{json}", out.strip())
    a, b, c, d = CH["tokens"][i]
    table1.append([t["id"], sum(v == w for v, w in zip(x, TRUTH[i])), ", ".join(check(t["text"], x)) or "none",
                   "yes" if rebuilt == CH["prompts"][i] else "no", ", ".join(reply_check(CH["replies"][i], t["text"], x)) or "none",
                   f"{a} / {b}", f"{c} / {d}", sum(CH["ms"][i])])

# Table 2: the checks on every temperature-0 answer, and lesson 7's agreement as a second check
def agree(m, combo, i):
    outs = E["runs"][m][combo]["out"][i * 4:i * 4 + 4]
    g, samples = read(outs[0]), [read(o) for o in outs[1:]]
    return g is not None and all(s is not None and s[j] == g[j] for s in samples for j in range(4))
table2, missed = [], Counter()
for m in (G, Q):
    rows = [(read(E["runs"][m][c]["out"][i * 4]), i, c) for c in sorted(E["runs"][m]) for i in range(8)]
    flags = [bool(check(TICKETS[i]["text"], x)) for x, i, _ in rows]
    wrong = [x != TRUTH[i] for x, i, _ in rows]
    either = [f or not agree(m, c, i) for f, (_, i, c) in zip(flags, rows)]
    for name, flag in (("checks", flags), ("checks, or samples disagree", either)):
        table2.append([m, name, len(rows), sum(wrong), sum(f and w for f, w in zip(flag, wrong)),
                       sum(f and not w for f, w in zip(flag, wrong)), sum(w and not f for f, w in zip(flag, wrong))])
    if m == Q:
        for (x, i, _), f, w in zip(rows, flags, wrong):
            if w and not f:
                missed.update(FIELDS[j] for j in range(4) if x[j] != TRUTH[i][j])

print(json.dumps({
    "The chain on gemma4:12b, ticket by ticket: step 1 extracts, the checks run, step 2 writes the reply": table1,
    "Checks after step 1 on every temperature-0 answer (16 prompts × 8 tickets per model)": table2,
    "Fields wrong in the qwen2.5-coder:1.5b answers the checks let through": [[f, missed[f]] for f in FIELDS],
}, indent=1))
