N = DATA["names"]
T = DATA["topics"]

def check_toy(ns):
    t = {"intro": "A", "keywords": "K: {keywords}.", "docs": "D:\n{docs}", "ask": "Q", "variants": {"both": ["intro", "keywords", "docs", "ask"], "docs": ["intro", "docs", "ask"]}}
    got = ns["name_prompt"](t, "both", ["x", "y"], ["one", "two"])
    assert got == "A\n\nK: x, y.\n\nD:\n- one\n- two\n\nQ", f"parts joined by a blank line, keywords by ', ', one '- ' line per document: got {got!r}"
    got = ns["name_prompt"](t, "docs", ["x"], ["one"])
    assert got == "A\n\nD:\n- one\n\nQ", f"the 'docs' variant leaves the keywords out: got {got!r}"

def check_recorded(ns):
    bad = []
    for key, sent in N["prompts"].items():
        _, variant, t = key.split(":")
        if ns["name_prompt"](N["templates"], variant, T["representations"]["stopwords"]["words"][t], T["representative_docs"][t]) != sent:
            bad.append(key)
    assert not bad, f"{len(bad)} of {len(N['prompts'])} prompts differ from what was sent to gemma4:12b, e.g. {bad[:3]}"
