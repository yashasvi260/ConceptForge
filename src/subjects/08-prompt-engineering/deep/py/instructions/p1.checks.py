I, M = DATA["instructions"], DATA["m06"]
L, D = M["labels"], M["descriptions"]

def check_toy(ns):
    got = ns["build_prompt"]("hi", ["a", "b"], ["first", "second"], order=[1, 0])
    want = ("You route messages from a bank's customers. Choose exactly one category for the message.\n\nCategories:\n"
            "- b: second\n- a: first\n\nAnswer with the category name only.\n\nMessage: hi\nCategory:")
    assert got == want, f"order lists label indices, each label keeps its own description:\n{got!r}\nwanted\n{want!r}"

def check_recorded(ns):
    """Every recorded prompt but "bare", character for character."""
    args = {"names": {}, "descriptions": {"descriptions": D}, "message-first": {"descriptions": D, "message_first": True},
            "guard": {"descriptions": D, "guard": True}}
    args.update({o: {"descriptions": D, "order": I["orders"][o]} for o in ("reversed", "shuffle1", "shuffle2", "shuffle3")})
    text = M["test"]["texts"][7]
    for kind, kw in args.items():
        got, want = ns["build_prompt"](text, L, **kw), I["prompts"][kind].replace("{message}", text)
        assert got == want, f"{kind}: first difference at character {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))}:\n{got!r}\nwanted\n{want!r}"
