import math
E = DATA["extraction"]
TRUTH = [(t["gold"]["category"], t["gold"]["amount"], t["gold"]["currency"], t["gold"]["urgent"]) for t in E["task"]["tickets"]]

def check_span(ns):
    s = '{"reasoning": "the category is fraud", "category": "card", "category" : "fraud", "amount": -12.5}'
    got = ns["value_span"](s, "category")
    assert got == (s.rindex('"fraud"'), s.rindex('"fraud"') + 7), f'the value after the last "category": {got}'
    assert ns["value_span"](s, "amount") == (s.rindex("-12.5"), len(s) - 1)
    assert ns["value_span"](s, "urgent") is None

def check_prob(ns):
    p = ns["value_prob"]([2, 3, 4], [-0.1, -0.2, -0.3], (3, 6))
    assert abs(p - math.exp(-0.5)) < 1e-12, f"tokens 2..5 and 5..9 overlap 3..6: exp(-0.2 - 0.3); got {p}"
    p = ns["value_prob"]([2, 3, 4], [-0.1, -0.2, -0.3], (2, 5))
    assert abs(p - math.exp(-0.2)) < 1e-12, f"a token that ends where the value starts isn't part of it; got {p}"

def check_real(ns):
    Q = "qwen2.5-coder:1.5b"
    out, (lengths, logprobs) = E["runs"][Q]["r0f0c1s0"]["out"][0], E["lp"][Q]["r0f0c1s0"][0]
    span = ns["value_span"](out, "category")
    assert span, "value_span found no category in x1's answer"
    p = ns["value_prob"](lengths, logprobs, span)
    assert abs(p - 0.9991) < 1e-4, f'x1, reasoning first: "transfer" at {p:.4f}'
    sure = 0
    for c, runs in E["lp"][Q].items():
        for t, (lengths, logprobs) in enumerate(runs):
            out = E["runs"][Q][c]["out"][t * 4]
            a = ns["read"](out)
            for j, key in enumerate(["category", "amount", "currency", "urgent"] if a else []):
                sure += a[j] != TRUTH[t][j] and ns["value_prob"](lengths, logprobs, ns["value_span"](out, key)) > 0.9
    assert sure == 35, f"qwen's wrong temperature-0 fields with probability over 0.9: {sure}"
