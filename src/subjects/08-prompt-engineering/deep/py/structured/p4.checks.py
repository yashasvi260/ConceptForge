import math
E = DATA["extraction"]
SCHEMA = E["task"]["schema"]
WITH_REASONING = {**SCHEMA, "properties": {"reasoning": {"type": "string"}, **SCHEMA["properties"]}}

def check_mask(ns):
    got = ns["mask"]('{"category": "', [["payment", math.log(0.3)], ["loan", math.log(0.2)], ["card", math.log(0.2)], ["bank", math.log(0.1)]], SCHEMA)
    assert [t for t, _ in got] == ["loan", "card"], f"only categories in the list: {got}"
    assert all(abs(p - 0.5) < 1e-9 for _, p in got), f"0.2 and 0.2 renormalised are 0.5 each: {got}"
    st = E["steps"]["qwen2.5-coder:1.5b"]["r0f1c0s1:x7"]
    got = dict(ns["mask"]("".join(t for t, _, _ in st[:3]), st[3][2], SCHEMA))
    assert abs(got["loan"] - 0.533) < 0.001 and "payment" not in got, f"qwen's x7: payment ruled out, loan 0.297 becomes 0.533 of the allowed: {got}"

def check_overrides(ns):
    o = {(m, k): ns["overrides"](st, WITH_REASONING if k.startswith("r0f0c1") else SCHEMA) for m, r in E["steps"].items() for k, st in r.items()}
    assert sum(map(len, o.values())) == 41, f"41 overrides in the 35 recorded runs; got {sum(map(len, o.values()))}"
    assert [x[2:] for x in o[("qwen2.5-coder:1.5b", "r0f1c0s1:x7")]] == [("```", '{"'), ("payment", "loan")], o[("qwen2.5-coder:1.5b", "r0f1c0s1:x7")]
    assert [x[0] for x in o[("qwen2.5-coder:1.5b", "r0f0c1s1:x3")]] == [1, 4, 63, 65], "x3: the first token, the reasoning key, then the reasoning cut short (token 79, a newline Ollama refused, is allowed by JSON)"
