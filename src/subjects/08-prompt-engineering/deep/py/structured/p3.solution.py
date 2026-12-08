import re

def word(w):  # (pattern for w partly written, pattern for w whole)
    return "|".join(re.escape(w[:i]) for i in range(1, len(w) + 1)) or "(?!)", re.escape(w)

def alternatives(sub):
    types = sub.get("type", [])
    types = types if isinstance(types, list) else [types]
    words = [json.dumps(e) for e in sub["enum"]] if "enum" in sub else [w for t, w in (("boolean", "true"), ("boolean", "false"), ("null", "null")) if t in types]
    alts = [word(w) for w in words]
    if "number" in types:
        alts.append((r"-|-?\d+(\.\d*)?", r"-?\d+(\.\d+)?"))
    if "string" in types and "enum" not in sub:
        alts.append((r'"(?:[^"\\]|\\.)*\\?', r'"(?:[^"\\]|\\.)*"'))
    return alts

def can_continue(text, schema):
    """True while text can still grow into an object that fits the schema, its keys in the schema's order."""
    parts = [[word("{")]]
    for i, (k, sub) in enumerate(schema["properties"].items()):
        parts += [[word("," if i else "")], [word(json.dumps(k))], [word(":")], alternatives(sub)]
    s = text
    for part in parts + [[word("}")]]:
        s = s.lstrip(" \t\n")
        if not s or any(re.fullmatch(p, s, re.S) for p, _ in part):
            return True  # nothing left, or s stops partway through this part
        m = next((m for _, f in part if (m := re.match(f, s, re.S))), None)
        if m is None:
            return False
        s = s[m.end():]
    return s.strip(" \t\n") == ""

SCHEMA = DATA["extraction"]["task"]["schema"]
for text in ['{"category": "lo', '{"category": "payment"', '```json', '{"category": "card", "amount": 12.']:
    print(repr(text), can_continue(text, SCHEMA))
