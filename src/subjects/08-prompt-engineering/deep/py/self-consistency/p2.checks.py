def check_majority(ns):
    m = ns["majority"]
    assert abs(m(0.7, 1) - 0.7) < 1e-12, "one answer: its own chance"
    assert abs(m(0.7, 3) - 0.784) < 1e-12, f"3 answers at 0.7: 0.7³ + 3 × 0.7² × 0.3 = 0.784, got {m(0.7, 3)}"
    assert abs(m(0.6, 2) - 0.6) < 1e-12, f"2 answers at 0.6: both right 0.36, a tie 0.48 counts half, so 0.6; got {m(0.6, 2)}"
    assert abs(m(0.5, 9) - 0.5) < 1e-12 and abs(m(0.7, 40) - 0.99566) < 1e-5
    assert m(0.4, 9) < m(0.4, 3) < 0.4, "below one half, every extra answer makes the vote worse"

def check_needed(ns):
    n = ns["samples_needed"]
    assert n(0.7, 0.95) == 17, f"at 0.7 per answer, 17 answers reach 95%: {n(0.7, 0.95)}"
    assert n(0.9, 0.9) == 1 and n(0.6, 0.9) == 41
    assert n(0.5, 0.6) is None and n(0.4, 0.5) is None, "a coin flip or worse never gets there"
