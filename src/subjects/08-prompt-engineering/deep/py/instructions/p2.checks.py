I, M = DATA["instructions"], DATA["m06"]
L = M["labels"]

def check_toy(ns):
    p = ns["parse_label"]
    cases = [("lost_card", "lost_card"), ('The message falls under the category of "arrival."', "arrival"),
             ("Lost card", "lost_card"), ("  DECLINED\n", "declined")]
    for answer, want in cases:
        assert p(answer, L) == want, f"{answer!r} names {want}: got {p(answer, L)!r}"

def check_not_a_category(ns):
    p = ns["parse_label"]
    for answer in ["broken_card", "pending", "declined_cash_withdrawal", "none", "Please provide the customer's message."]:
        assert p(answer, L) is None, f"{answer!r} names none of the ten categories: got {p(answer, L)!r}"
    assert p("None", L, allow_none=True) == "none", "with the guard, none is an answer"

def check_first_mention(ns):
    got = ns["parse_label"]("This is unknown_payment, not declined.", L)
    assert got == "unknown_payment", f"two categories named: take the one that comes first, got {got!r}"

def check_recorded(ns):
    y = M["test"]["y"]
    for model, want in [("gemma4:12b", 271), ("qwen2.5-coder:1.5b", 139)]:
        outs = I["runs"][model]["bare/test"]["out"]
        right = sum(ns["parse_label"](o, L) == L[t] for o, t in zip(outs, y))
        assert right == want, f"{model}, bare prompt: {right} answers parsed to the right category, the lesson's parser finds {want}"
