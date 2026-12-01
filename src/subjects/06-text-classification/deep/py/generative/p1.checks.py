labels = [l["id"] for l in DATA["labels"]]

def check_clean_ups(ns):
    for s in ("arrival", " Arrival. ", '"arrival"', "ARRIVAL\n"):
        assert ns["parse_label"](s, labels) == 0, f"{s!r} should parse as arrival"

def check_rejects(ns):
    # qwen2.5-coder:1.5b really answered "pending": it could be either pending label, so it must not be guessed.
    for s in ("pending", "", "arrival or declined", "I think it is declined"):
        assert ns["parse_label"](s, labels) == -1, f"{s!r} is not exactly one label: return -1"

def check_real_accuracy(ns):
    for model, want in (("gemma4:12b", 0.8825), ("qwen2.5-coder:1.5b", 0.7175)):
        out = DATA["llm"][model]["descriptions/test"]["out"]
        got = ns["accuracy"]([ns["parse_label"](o, labels) for o in out], DATA["y"]["test"])
        assert abs(got - want) < 1e-9, f"{model} gets {want} with descriptions, got {got}"

def check_unparsed_counts_as_wrong(ns):
    assert ns["accuracy"]([0, -1], [0, 1]) == 0.5, "an unparsable answer is a wrong answer"
