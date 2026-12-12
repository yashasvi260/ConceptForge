E = DATA["extraction"]

def check_fill(ns):
    fill = ns["fill"]
    assert fill("Dear {name},", name="Ann") == "Dear Ann,"
    got = fill("Message: {ticket}\nData: {json}", ticket="my code is {json}", json="{}")
    assert got == "Message: my code is {json}\nData: {}", f"text put in is never filled again (one pass): {got!r}"
    for bad in ({"name": "Ann", "city": "Leeds"}, {}):
        try:
            fill("Dear {name},", **bad)
        except ValueError:
            continue
        raise AssertionError(f"a slot without a value, or a value without a slot, is an error: {bad}")

def check_real(ns):
    for i, t in enumerate(E["task"]["tickets"]):
        got = ns["step2_prompt"](t["text"], ns["read"](E["runs"]["gemma4:12b"]["r1f1c0s1"]["out"][i * 4]))
        assert got == E["chain"]["prompts"][i], f"{t['id']}: not the recorded step 2 prompt:\n{got}"
    p = ns["step2_prompt"](E["task"]["tickets"][2]["text"], ns["read"](E["runs"]["qwen2.5-coder:1.5b"]["r1f1c1s1"]["out"][8]))
    assert "reasoning" not in p and '"category":"account"' in p, "only the four values go on to step 2, not the text around them"
