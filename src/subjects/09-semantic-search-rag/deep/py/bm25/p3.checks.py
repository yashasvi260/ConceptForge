G = DATA["bm25"]
cell = lambda k1, b: next(g for g in G["grid"] if g["k1"] == k1 and g["b"] == b)

def check_tune(ns):
    (k1, b), a, bb = ns["tune"]([0.5, 1.2, 2.0], [0.25, 0.75])
    best = max(((k, x) for k in (0.5, 1.2, 2.0) for x in (0.25, 0.75)), key=lambda kb: cell(*kb)["A"]["rr"])
    assert (k1, b) == best, f"chosen on half A, the best of these six settings is k1 = {best[0]}, b = {best[1]}; got {(k1, b)}"
    assert abs(a - cell(*best)["A"]["rr"] / 250) < 1e-6, f"MRR on half A should be {cell(*best)['A']['rr'] / 250:.4f}, got {a}"
    assert abs(bb - cell(*best)["B"]["rr"] / 250) < 1e-6, f"MRR on half B should be {cell(*best)['B']['rr'] / 250:.4f}, got {bb}"
    assert bb < a, "the half you tuned on looks better than the half you didn't"
