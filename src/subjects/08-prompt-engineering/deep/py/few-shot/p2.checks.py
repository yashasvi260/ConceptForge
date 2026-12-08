YTR, YTE = DATA["m06"]["train"]["y"], DATA["m06"]["test"]["y"]

def check_vote(ns):
    v = ns["vote"]
    assert v([3, 1, 1]) == 1, "the majority wins even when it isn't first"
    assert v([2, 5, 5, 2]) == 2, "a tie goes to the category that comes first"
    assert v([7]) == 7

def check_toy(ns):
    s = ns["example_stats"]([[0, 1], [2, 3]], [0, 1, 1, 1], [1, 0])
    assert s["covered"] == 1, f"query 0 (category 1) has a 1 among [0, 1]; query 1 (category 0) has none: {s}"
    assert abs(s["same_category"] - 0.25) < 1e-12, f"1 of the 4 examples has its query's category: {s}"
    assert abs(s["distinct"] - 1.5) < 1e-12, f"2 categories, then 1: {s}"
    assert s["vote_right"] == 0, f"query 0 ties 0 and 1, and 0 comes first: {s}"

def check_real(ns):
    s = ns["example_stats"](ns["nearest"](ns["X_test"], ns["X_train"], 4), YTR, YTE)
    assert s["covered"] == 389 and s["vote_right"] == 358, f"4 nearest examples: category among them for 389, vote right for 358; got {s}"

def check_random(ns):
    r = ns["random_covered"]
    assert abs(r(1) - 0.1) < 1e-12, f"one random example has a given category 1 time in 10: {r(1)}"
    assert abs(r(4) - (1 - (360 * 359 * 358 * 357) / (400 * 399 * 398 * 397))) < 1e-12, f"without replacement: {r(4)}"
