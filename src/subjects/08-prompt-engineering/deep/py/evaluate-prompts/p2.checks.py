G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"

def check_mcnemar(ns):
    m, c = ns["mcnemar"], ns["correct"]
    only_a, only_b, p = m(c(Q, "letters"), c(Q, "fewshot"))
    assert (only_a, only_b) == (45, 61), f"qwen, letters → fewshot: 45 queries only letters got right, 61 only fewshot; got {(only_a, only_b)}"
    assert abs(p - 0.144782) < 1e-5, f"p = 0.145 (two-sided: double the tail); got {p:.4f}"
    assert m([1] * 5 + [0] * 5, [0] * 5 + [1] * 5)[2] == 1.0, "an even split is p = 1, never more"
    assert m([1, 1, 0], [1, 1, 0]) == (0, 0, 1.0), "no queries differ: nothing to test"
    p = m([1] * 10 + [1] * 300, [0] * 10 + [1] * 300)[2]
    assert abs(p - 2 / 1024) < 1e-12, f"10 to 0: p = 2 × (1/2)^10, whatever the 300 queries both got right; got {p}"
    _, _, p = m(c(Q, "descriptions"), c(Q, "shuffle2"))
    assert p < 1e-10, f"qwen, descriptions → shuffle2 (62 to 8): p = {p}"

def check_intervals(ns):
    c = ns["correct"]
    a, b = c(G, "letters"), c(G, "fewshot")
    lo, hi = ns["paired_interval"](a, b)
    assert abs(lo + 0.024815) < 1e-5 and abs(hi - 0.029815) < 1e-5, f"gemma, letters → fewshot, paired: −2.5 to +3.0 points; got {lo:.4f} to {hi:.4f}"
    ulo, uhi = ns["unpaired_interval"](a, b)
    assert uhi - ulo > 1.6 * (hi - lo), "the same queries answered by both: the paired interval is much narrower"
    assert ns["paired_interval"](a, a) == (0.0, 0.0), "a prompt against itself: no difference, no doubt"
