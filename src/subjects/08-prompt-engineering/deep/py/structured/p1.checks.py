from collections import Counter
RUNS = DATA["extraction"]["runs"]

def check_toy(ns):
    r = ns["read_json"]
    assert r('{"a": 1}') == ({"a": 1}, "as written")
    assert r('```json\n{"a": 1}\n```') == ({"a": 1}, "fence removed"), r('```json\n{"a": 1}\n```')
    got = r('So the answer is {"a": {"b": 2}} and {"c": 3}.')
    assert got == ({"c": 3}, "last block"), f"the last balanced block, not the first: {got}"
    got = r('Final: {"a": {"b": 2}}')
    assert got == ({"a": {"b": 2}}, "last block"), f"count braces so a nested object stays whole: {got}"
    assert r("no JSON here") == (None, None)
    assert r('{"a": 1, // a comment\n}') == (None, None), "a block that isn't valid JSON gives (None, None)"

def check_real(ns):
    hows = {m: Counter(ns["read_json"](o)[1] for c, r in RUNS[m].items() if c.endswith("s0") for o in r["out"]) for m in RUNS}
    q = hows["qwen2.5-coder:1.5b"]
    assert (q["as written"], q["fence removed"], q["last block"], q[None]) == (31, 92, 132, 1), f"qwen without the schema (256 answers): {dict(q)}"
    g = hows["gemma4:12b"]
    assert (g["as written"], g["fence removed"], g["last block"]) == (30, 98, 128), f"gemma without the schema: {dict(g)}"
