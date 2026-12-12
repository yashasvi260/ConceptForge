import random
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"

def check_pick(ns):
    pick, c = ns["pick_and_check"], ns["correct"]
    all_right = [q for q in range(400) if all(c(G, p)[q] for p in ns["PROMPTS"])]
    assert pick(G, all_right[:5], [0])[:2] == ("bare", 1.0), "every prompt ties on these queries: the first in PROMPTS wins"
    assert pick(Q, list(range(400)), list(range(400))) == ("descriptions", 0.7175, 0.7175)
    rng, gap, desc = random.Random(7), 0.0, 0
    for _ in range(60):
        q = rng.sample(range(400), 400)
        name, dev, other = pick(G, q[:200], q[200:])
        gap += (dev - other) / 60
        desc += pick(Q, q[:200], q[200:])[0] == "descriptions"
    assert gap > 0.007, f"gemma's winner scores better where it was chosen than on the other half: {100 * gap:.2f} points on average"
    assert desc >= 50, f"qwen's descriptions prompt is really better: it wins almost every split ({desc} of 60)"

def check_holm(ns):
    h = ns["holm"]
    assert h([0.04, 0.02, 0.013, 0.001]) == 4, "0.001 ≤ 0.05/4, 0.013 ≤ 0.05/3, 0.02 ≤ 0.05/2, 0.04 ≤ 0.05: all four"
    assert h([0.001, 0.03, 0.04, 0.045]) == 1, "0.03 > 0.05/3 stops it: the larger ones are not tested"
    assert h([]) == 0 and h([0.2, 0.3]) == 0
    for m, want in ((G, 19), (Q, 32)):
        c = ns["correct"]
        ps = [ns["mcnemar"](c(m, x), c(m, y))[2] for i, x in enumerate(ns["PROMPTS"]) for y in ns["PROMPTS"][i + 1:]]
        assert h(ps) == want, f"{m}'s 55 pairs: {want} survive Holm, got {h(ps)}"

def check_needed(ns):
    n = ns["queries_needed"]
    assert (n(0.04, 0.27), n(0.10, 0.27), n(0.02, 0.08)) == (1323, 210, 1568), f"got {(n(0.04, 0.27), n(0.10, 0.27), n(0.02, 0.08))}"
