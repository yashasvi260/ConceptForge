L = [l["id"] for l in DATA["labels"]]
D = [l["description"] for l in DATA["labels"]]

def check_lettered_lines(ns):
    p = ns["build_prompt"]("Where is my card?", L, D).split("\n")
    for i, (a, d) in enumerate(zip(L, D)):
        line = f"{'ABCDEFGHIJ'[i]}. {a}: {d}"
        assert line in p, f"missing the line {line!r}"

def check_message_last(ns):
    p = ns["build_prompt"]("Where is my card?", L, D)
    assert p.endswith("Letter:"), "end with 'Letter:' so that the very next token is the answer"
    assert p.index("Where is my card?") > p.index(L[-1]), "put the message after the categories"

def check_message_is_not_a_template(ns):
    p = ns["build_prompt"]("{labels} {message}", L, D)
    assert "{labels} {message}" in p, "the message may contain braces: insert it as plain text"
