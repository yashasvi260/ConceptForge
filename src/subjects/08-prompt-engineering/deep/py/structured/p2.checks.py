E = DATA["extraction"]
SCHEMA = E["task"]["schema"]

def check_types(ns):
    h = ns["has_type"]
    assert h(3, "number") and h(2.5, "number") and h(3, "integer") and not h(2.5, "integer")
    assert not h(True, "number") and not h(False, "integer"), "True and False are ints in Python, but not JSON numbers"
    assert not h("3", "number") and h(None, "null") and h(False, "boolean")

def check_toy(ns):
    p = ns["problems"]
    good = {"category": "card", "amount": None, "currency": "GBP", "urgent": False}
    assert p(good, SCHEMA) == [], p(good, SCHEMA)
    bad = {"category": "payment", "amount": "2500", "urgent": "true"}
    got = p(bad, SCHEMA)
    assert len(got) == 4 and sum("currency" in g for g in got) == 1, f"category, amount, urgent wrong and currency missing: {got}"
    assert all(g.startswith("$") for g in got), f"each problem starts with its path: {got}"
    assert p(None, SCHEMA) and p([good], SCHEMA), "not an object"
    assert p({**good, "amount": True}, SCHEMA), "true is not a number"

def check_real(ns):
    p, r = ns["problems"], ns["read_json"]
    for m in E["runs"]:
        with_schema = sum(bool(p(r(o)[0], {**SCHEMA, "properties": {"reasoning": {"type": "string"}, **SCHEMA["properties"]}})) for c, x in E["runs"][m].items() if c.endswith("s1") for o in x["out"])
        assert with_schema == 0, f"{m} with the schema: every answer fits; got {with_schema} that don't"
    for m in E["runs"]:
        without = sum(bool(ns["problems"](ns["read_json"](o)[0], SCHEMA)) for c, r in E["runs"][m].items() if c.endswith("s0") for o in r["out"])
        want = {"gemma4:12b": 0, "qwen2.5-coder:1.5b": 24}[m]
        assert without == want, f"{m} without the schema: {want} of 256 answers break it; got {without}"
