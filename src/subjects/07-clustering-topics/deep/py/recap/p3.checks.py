S = DATA["pipeline_swaps"]

def check_toy(ns):
    m, sd, lo, hi = ns["spread"]([1, 3])
    assert (m, sd, lo, hi) == (2, 1, 1, 3), f"mean 2, standard deviation 1 (np.std), range 1–3: got {(m, sd, lo, hi)}"
    assert ns["verdict"]([0.9, 0.92], [0.8, 0.85]) == "better"
    assert ns["verdict"]([0.7, 0.75], [0.8, 0.85]) == "worse"
    assert ns["verdict"]([0.9, 0.84], [0.85, 0.86]) == "overlap", "a higher mean isn't enough: 0.84 is below 0.85, so the ranges overlap"

def check_recorded(ns):
    for name, s in S.items():
        got = ns["spread"]([r["ari"] for r in s["rows"]])
        want = s["summary"]["ari"]
        assert abs(got[0] - want["mean"]) < 1e-4 and abs(got[1] - want["sd"]) < 1e-4, f"{name}: mean/sd should be {want['mean']}/{want['sd']}, got {got[0]:.4f}/{got[1]:.4f}"
    a = [r["ari"] for r in S["no_reduction"]["rows"]]; b = [r["ari"] for r in S["default"]["rows"]]
    assert ns["verdict"](a, b) == "worse", "HDBSCAN on the raw 384-D vectors loses to the default pipeline on every seed"
