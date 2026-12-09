import collections, json, re

def read(answer):
    """An answer's four fields as values you can compare, or None if the answer can't be read."""
    x = parse(answer)
    if not fits(x):
        return None
    # TODO: make equal answers compare equal (the currency code "gbp" is GBP)
    return (x["category"], x["amount"], x["currency"], x["urgent"])

def votes(answers, j):
    """Field j of each answer read; an answer that can't be read has no vote. A null amount is a value."""
    # TODO: answers holds read() results; skip the None ones
    return [a[j] if a else None for a in answers]

def vote(values):
    """The most common value; a tie goes to the value seen first; "no answer" if there are no values."""
    # TODO: count the values
    return values[0] if values else "no answer"

# Given: lesson 5's reader (as written, without the ``` fence, else the last {...} block) and the schema's types
E = DATA["extraction"]
CATS, FIELDS = E["task"]["schema"]["properties"]["category"]["enum"], ["category", "amount", "currency", "urgent"]
def parse(out):
    s, depth = re.sub(r"^```(?:json)?\s*|\s*```$", "", out.strip()), 0
    for i in [None] + list(range(s.rfind("}"), -1, -1)):
        depth += {"}": 1, "{": -1}.get(s[i], 0) if i is not None else 0
        if i is None or (s[i] == "{" and depth == 0):
            try:
                return json.loads(s if i is None else s[i:s.rfind("}") + 1])
            except ValueError:
                if i is not None: return None
def fits(x):
    return (isinstance(x, dict) and all(k in x for k in FIELDS) and x["category"] in CATS and isinstance(x["urgent"], bool)
            and (x["amount"] is None or type(x["amount"]) in (int, float)) and (x["currency"] is None or isinstance(x["currency"], str)))

answers = [read(o) for o in E["runs"]["qwen2.5-coder:1.5b"]["r0f0c0s0"]["out"][28:32]]   # x8: temperature 0, 3 at 0.8
print(answers, "\nurgent, the 3 samples' vote:", vote(votes(answers[1:], 3)))
