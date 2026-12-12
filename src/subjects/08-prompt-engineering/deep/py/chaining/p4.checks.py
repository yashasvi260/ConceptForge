import itertools

def replay(numbers, path):
    """True if every step uses numbers still left and gets its arithmetic right, ending on 24 alone."""
    left = [float(n) for n in numbers]
    for x, op, y, v in path:
        for n in (x, y):
            k = next((i for i, m in enumerate(left) if abs(m - n) < 1e-6), None)
            if k is None: return False
            left.pop(k)
        if abs({"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else float("nan")}[op] - v) > 1e-9: return False
        left.append(v)
    return len(left) == 1 and abs(left[0] - 24) < 1e-6

def check_value(ns):
    v = ns["value"]
    assert v((24.0,)) == 1 and v((23.0,)) == 0, "one number: 1 if it is 24, else 0"
    assert v((3.0, 8.0)) == 1 and v((5.0, 7.0)) == 0, "two numbers: 1 if one more step makes 24 (3 × 8), else 0 (5 and 7 can't)"
    assert v((1.0, 2.0, 20.0)) == -4 and v((1.0, 2.0, 30.0)) == -6, "three numbers: minus the distance of the one nearest 24"

def check_search(ns):
    s = ns["search"]
    got = s((2, 2, 2, 2), 1)[1]
    assert got == 15, f"2 2 2 2, b = 1: 15 states scored; the same numbers reached twice count once (2 + 2 and 2 × 2 both leave 2 2 4): {got}"
    path, scored = s((1, 2, 4, 7), 1)
    assert path is None and scored == 51, f"1 2 4 7, b = 1: the nearest-24 state leads nowhere, after 51 states scored; got {path}, {scored}"
    path, scored = s((1, 2, 4, 7), 3)
    assert path and replay((1, 2, 4, 7), path) and scored == 91, f"1 2 4 7, b = 3: a valid way to 24 after 91 states; got {path}, {scored}"

def check_real(ns):
    got = [sum(ns["search"](p, b)[0] is not None for p in ns["PUZZLES"]) for b in (1, 5)]
    assert got == [457, 1021], f"of the 1,362 puzzles, solved keeping 1 and 5 states per step: {got}"
