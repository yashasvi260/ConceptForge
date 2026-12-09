# Worked example for "self-consistency": the module's extraction recordings (Ollama 0.40.18): 16 prompts × 8 tickets,
# each answered once at temperature 0 (sample 0, with token log-probabilities) and three times at 0.8 (samples 1-3).
# No model was run for this lesson.
import json
import math
import re
from collections import Counter
E = DATA["m08"]["extraction"]
GOLD = [t["gold"] for t in E["task"]["tickets"]]
CATS = E["task"]["schema"]["properties"]["category"]["enum"]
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
    return (x["category"], None if x["amount"] is None else float(x["amount"]), x["currency"].upper() if x["currency"] else None, x["urgent"])
TRUTH = [(g["category"], None if g["amount"] is None else float(g["amount"]), g["currency"], g["urgent"]) for g in GOLD]
def vote(values):
    """The most common value; a tie goes to the one seen first. No values, no answer."""
    c = Counter(values)
    return max(c, key=lambda v: (c[v], -values.index(v))) if c else "no answer"

def cases(model):
    """(prompt, ticket, the 4 answers read, sample 0's output) for every prompt and ticket."""
    runs = E["runs"][model]
    return [(c, t, [read(runs[c]["out"][t * 4 + s]) for s in range(4)], runs[c]["out"][t * 4]) for c in sorted(runs) for t in range(8)]
def votes(answers, j):
    """Field j of every readable answer: an answer that can't be read has no vote (None is a value: "no amount")."""
    return [a[j] for a in answers if a is not None]

table1 = []
for m in (G, Q):
    for j, f in enumerate(FIELDS):
        greedy = single = voted = 0
        for _, t, ans, _ in cases(m):
            truth = TRUTH[t][j]
            greedy += ans[0] is not None and ans[0][j] == truth
            single += sum(a is not None and a[j] == truth for a in ans[1:])
            voted += vote(votes(ans[1:], j)) == truth
        table1.append([m, f, greedy, f"{single / 3:.1f}", voted])

# Majority of k independent answers, each right with probability p (a tie counts as half right)
def majority(p, k):
    total = 0.0
    for r in range(k + 1):
        w = math.comb(k, r) * p ** r * (1 - p) ** (k - r)
        total += w if 2 * r > k else w / 2 if 2 * r == k else 0
    return total
table2 = [[p] + [f"{majority(p, k):.3f}" for k in (1, 3, 5, 9, 40)] for p in (0.4, 0.6, 0.7, 0.9)]

# Agreement: how many of the 3 samples at 0.8 give the temperature-0 answer's value; and that value's token probability
def value_prob(out, lengths, logprobs, key):
    keys = list(re.finditer(r'"%s"\s*:\s*' % key, out))
    if not keys:
        return None
    m = re.compile(r'"[^"]*"|-?[\d.]+|true|false|null').match(out, keys[-1].end())
    if not m:
        return None
    lp, pos = 0.0, 0
    for n, l in zip(lengths, logprobs):
        if pos < m.end() and pos + n > m.start():
            lp += l
        pos += n
    return math.exp(lp)
rows = []   # (field, agreement 0-3, probability, right)
for c, t, ans, out in cases(Q):
    lengths, logprobs = E["lp"][Q][c][t]
    for j, f in enumerate(FIELDS):
        if ans[0] is None:   # unreadable at temperature 0: nothing to agree with, no value to score
            rows.append((f, 0, None, False))
            continue
        rows.append((f, votes(ans[1:], j).count(ans[0][j]), value_prob(out, lengths, logprobs, f), ans[0][j] == TRUTH[t][j]))
table3 = [[k, sum(r[1] == k for r in rows), sum(r[1] == k and r[3] for r in rows), sum(r[1] == k and not r[3] for r in rows),
           f"{100 * sum(r[1] == k and r[3] for r in rows) / sum(r[1] == k for r in rows):.0f}%"] for k in (0, 1, 2, 3)]

def auc(right, wrong):
    """The chance a right answer scores higher than a wrong one (ties count half)."""
    return sum((a > b) + (a == b) / 2 for a in right for b in wrong) / (len(right) * len(wrong))
scored = [(a, -1.0 if p is None else p, ok) for _, a, p, ok in rows]
budget = sum(a < 3 for a, _, _ in scored)
by_prob = sorted(scored, key=lambda r: r[1])[:budget]
wrong = sum(not ok for *_, ok in scored)
table4 = [
    ["samples agreeing with it (of 3)", f"{auc([a for a, _, ok in scored if ok], [a for a, _, ok in scored if not ok]):.3f}", budget, sum(not ok for a, _, ok in scored if a < 3)],
    ["probability of its value's tokens", f"{auc([p for _, p, ok in scored if ok], [p for _, p, ok in scored if not ok]):.3f}", budget, sum(not ok for *_, ok in by_prob)],
]

print(json.dumps({
    "One answer or a vote: fields right, 16 prompts × 8 tickets (128 per field)": table1,
    "Right more often than not: the chance a majority of k answers is right, if each is right with probability p": table2,
    "qwen2.5-coder:1.5b's temperature-0 fields, by how many of its 3 samples at 0.8 agree (512 fields)": table3,
    f"Flagging qwen2.5-coder:1.5b's {wrong} wrong fields (of 512) for review": table4,
}, indent=1))
