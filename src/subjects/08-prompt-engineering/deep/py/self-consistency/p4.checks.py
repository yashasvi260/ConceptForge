E = DATA["extraction"]

def check_agreement(ns):
    g, s = ("card", None, None, True), [("card", None, None, False), None, ("card", 5, "EUR", True)]
    got = [ns["agreement"](g, s, j) for j in range(4)]
    assert got == [2, 1, 1, 1], f"samples giving each field the same value as the temperature-0 answer (a null currency agrees with null): {got}"
    assert ns["agreement"](None, [None, None, None], 0) == 0, "an answer that can't be read has nothing to agree with"

def check_auc(ns):
    assert ns["auc"]([3, 2], [1, 2]) == 0.875, "4 pairs: 3 higher, 1 tie (half)"
    assert ns["auc"]([1], [2]) == 0 and ns["auc"]([2, 2], [2]) == 0.5
    assert ns["caught"]([0.9, 0.1, 0.5, 0.2], [True, False, True, False], 2) == 2
    assert ns["caught"]([1, 0, 0, 1], [False, True, False, False], 1) == 0, "on a tie, the earlier answer goes first"

def check_real(ns):
    Q, rows = "qwen2.5-coder:1.5b", []
    for c, runs in E["lp"][Q].items():
        for t, (lengths, logprobs) in enumerate(runs):
            outs = E["runs"][Q][c]["out"][t * 4:t * 4 + 4]
            a, g = [ns["read"](o) for o in outs], E["task"]["tickets"][t]["gold"]
            for j, key in enumerate(["category", "amount", "currency", "urgent"]):
                p = ns["value_prob"](lengths, logprobs, ns["value_span"](outs[0], key)) if a[0] else -1.0
                rows.append((ns["agreement"](a[0], a[1:], j), p, a[0] is not None and a[0][j] == (g["category"], g["amount"], g["currency"], g["urgent"])[j]))
    ok = [r[2] for r in rows]
    got = [round(ns["auc"]([r[i] for r in rows if r[2]], [r[i] for r in rows if not r[2]]), 3) for i in (0, 1)]
    assert got == [0.874, 0.718], f"AUC of agreement and of token probability on qwen's 512 fields: {got}"
    got = [ns["caught"]([r[i] for r in rows], ok, 217) for i in (0, 1)]
    assert got == [77, 52], f"of 83 wrong fields, caught by reviewing 217, by agreement and by probability: {got}"
