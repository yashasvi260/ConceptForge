Q = "qwen2.5-coder:1.5b"

def check_bootstrap(ns):
    boot, c = ns["bootstrap"], ns["correct"]
    a, b = c(Q, "letters"), c(Q, "fewshot")
    lo, hi = boot(a, b, True)
    assert lo < 0.04 < hi, f"the interval contains the observed +4.0 points: {lo:.4f} to {hi:.4f}"
    assert abs(lo + 0.010) < 0.012 and abs(hi - 0.090) < 0.012, f"paired: close to the normal approximation's −1.0 to +9.0 points, got {lo:.4f} to {hi:.4f}"
    ulo, uhi = boot(a, b, False)
    assert abs(ulo + 0.029) < 0.015 and abs(uhi - 0.109) < 0.015, f"unpaired: close to −2.9 to +10.9 points, got {ulo:.4f} to {uhi:.4f}"
    assert uhi - ulo > 1.25 * (hi - lo), "resampling the two prompts apart loses the pairing: a wider interval"
    assert boot(a, b, True) == (lo, hi), "the same seed gives the same interval"

def check_edges(ns):
    a = ns["correct"](Q, "descriptions")
    assert ns["bootstrap"](a, a, True, reps=200) == (0, 0), "a prompt against itself, paired: every resample differs by 0"
    lo, hi = ns["bootstrap"](a, a, False, reps=200)
    assert lo < -0.03 and hi > 0.03, f"unpaired, even a prompt against itself looks uncertain: {lo:.3f} to {hi:.3f}"
