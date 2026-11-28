import numpy as np
H = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
R = dict(E=1.8172, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658)

def closed_form(C, f):
    G = ((f["alpha"] * f["A"]) / (f["beta"] * f["B"])) ** (1 / (f["alpha"] + f["beta"]))
    return G * (C / 6) ** (f["beta"] / (f["alpha"] + f["beta"]))

def check_loss(ns):
    got = float(ns["chinchilla_loss"](70e9, 1.4e12, R))
    want = 1.8172 + 482.01 / 70e9 ** 0.3478 + 2085.43 / 1.4e12 ** 0.3658
    assert abs(got - want) < 1e-9, f"Chinchilla (70B, 1.4T) under the replication fit: expected {want:.4f}, got {got:.4f}"
    assert float(ns["chinchilla_loss"](280e9, 300e9, R)) > got, "at the same compute, Gopher (280B, 300B tokens) should be predicted worse than Chinchilla"

def check_matches_closed_form(ns):
    for f in (H, R):
        for C in (1e21, 5.76e23, 1e25):
            N, D = ns["optimal_split"](C, f)
            assert abs(np.log10(N / closed_form(C, f))) < 0.003, f"at C = {C:.0e} the minimum is N = {closed_form(C, f):.3g} (Chinchilla Eq. 4); got {N:.3g}"
            assert abs(6 * N * D / C - 1) < 1e-9, "D must spend exactly the budget: D = C / (6N)"

def check_twenty_vs_ninety(ns):
    N, D = ns["optimal_split"](5.76e23, R)
    assert 60e9 < N < 85e9 and 15 < D / N < 22, f"the replication fit puts Gopher's budget at about 72B parameters, 18 tokens each (the real Chinchilla: 70B, 20); got {N:.3g}, {D / N:.0f}"
    N, D = ns["optimal_split"](5.76e23, H)
    assert 80 < D / N < 100, f"Hoffmann's published Eq. 10 asks for about 93 tokens per parameter at that budget; got {D / N:.0f}"
