# Worked example for "cot": GSM8K's reference solutions (200 test problems, written by people, no model answers) and
# the module's extraction recordings (Ollama 0.40.18), direct vs "reasoning first", without the schema: 4 prompts
# (with or without a system role and two examples) × 8 tickets × 4 samples = 128 answers per model and prompt.
# No model was run for this lesson.
import json
import re
import statistics
M = DATA["m08"]
GSM = M["gsm8k"]["test"]
E = M["extraction"]
GOLD = [t["gold"] for t in E["task"]["tickets"]]
CATS = E["task"]["schema"]["properties"]["category"]["enum"]
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"

# Reading the final answer (the same rules as the exercise, part 2)
NUM = r"\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?"
def value(s, pct=False):
    s = s.replace("$", "").replace(",", "")
    return float(s[:-1]) / (100 if pct else 1) if s.endswith("%") else float(s)
def numbers(text):
    return [value(n) for n in re.findall("-?" + NUM, text)]
def read_answer(text):
    m = re.search(r"answer is\s*(-?" + NUM + ")", text, re.I)
    return value(m.group(1)) if m else (numbers(text) or [None])[-1]

lines = {}
for p in GSM:
    n = len(p["solution"].split("\n"))
    lines[n] = lines.get(n, 0) + 1
readers = [
    ["first number", sum((numbers(p["solution"]) or [None])[0] == p["answer"] for p in GSM)],
    ["last number", sum((numbers(p["solution"]) or [None])[-1] == p["answer"] for p in GSM)],
    ["after \"The answer is\", with that line added", sum(read_answer(p["solution"] + f"\nThe answer is {p['answer']}.") == p["answer"] for p in GSM)],
]

# Checking the arithmetic (part 3): "numbers and operators = number", read with % as /100 or as a plain number
OP = r"\s*[-+*/x×]\s*"
EQ = re.compile(rf"(?<![\w.,$%*/+×=-])(?<![\d*/+x×-] )({NUM}(?:{OP}{NUM})+)\s*=\s*(-?{NUM})(?![\d,]|\.\d|{OP}[\d.$])")
def calc(expr, pct):
    return eval(re.sub(NUM, lambda n: repr(value(n.group(), pct)), re.sub("[x×]", "*", expr)))
def check_steps(text):
    return [(m.group(0), any(abs(calc(m.group(1), p) - value(m.group(2), p)) < 1e-9 * max(1, abs(value(m.group(2), p))) for p in (True, False)))
            for m in EQ.finditer(text)]
steps = [check_steps(p["solution"]) for p in GSM]
checked = [ok for s in steps for _, ok in s]
arith = [[sum(p["solution"].count("=") for p in GSM), len(checked), sum(checked), len(checked) - sum(checked), sum(bool(s) for s in steps)]]

# The extraction recordings: an answer's JSON is the last {...} block (lesson 5); one that breaks the schema scores no field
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
def fits(x):
    return (isinstance(x, dict) and all(k in x for k in ("category", "amount", "currency", "urgent")) and x["category"] in CATS
            and (x["amount"] is None or type(x["amount"]) in (int, float)) and (x["currency"] is None or isinstance(x["currency"], str))
            and isinstance(x["urgent"], bool))
FIELDS = ["category", "amount", "currency", "urgent"]
def fields_right(o, g):
    x = last_block(o)
    if not fits(x):
        return [False] * 4
    return [x["category"] == g["category"],
            x["amount"] == g["amount"] if x["amount"] is None or g["amount"] is None else abs(x["amount"] - g["amount"]) < 0.01,
            (x["currency"].upper() if x["currency"] else None) == g["currency"], x["urgent"] == g["urgent"]]
def pairs(model):
    """(direct run, reasoning-first run, ticket index, sample) for the same prompt otherwise, ticket and sample."""
    runs = E["runs"][model]
    return [(runs[c], runs[c[:4] + "c1s0"], i) for c in sorted(runs) if c.endswith("c0s0") for i in range(32)]

cost, fields = [], []
for m in (G, Q):
    ps = pairs(m)
    for name, k in (("direct", 0), ("reasoning first", 1)):
        rs = [(p[k], i) for *p, i in ps]
        after = sum(not re.search(r"(\}|```)\s*$", r["out"][i]) for r, i in rs)
        cost.append([m, name, round(sum(r["et"][i] for r, i in rs) / len(rs)), f"{statistics.median(r['ms'][i] for r, i in rs):.1f}", after])
    right = [(fields_right(a["out"][i], GOLD[i // 4]), fields_right(b["out"][i], GOLD[i // 4]), i % 4) for a, b, i in ps]
    for j, f in enumerate(FIELDS):
        d0 = [(a[j], b[j]) for a, b, s in right if s == 0]
        fields.append([m, f, sum(a[j] for a, _, _ in right), sum(b[j] for _, b, _ in right), sum(b[j] > a[j] for a, b, _ in right),
                       sum(b[j] < a[j] for a, b, _ in right), f"{sum(a for a, _ in d0)} → {sum(b for _, b in d0)}"])

print(json.dumps({
    "Lines of reasoning in the 200 GSM8K reference solutions": [[n, c] for n, c in sorted(lines.items())],
    "Reading the final answer out of the 200 reference solutions": readers,
    "Checking the arithmetic in the 200 reference solutions": arith,
    "Reasoning first on the 8 extraction tickets: what it cost (128 answers per model and prompt)": cost,
    "Field by field: direct vs reasoning first, the same prompt, ticket and sample (128 pairs per field)": fields,
}))
