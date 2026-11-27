import math
runs = DATA["runs"]["groups"]["schedule"]

def check_shape(ns):
    f = ns["lr_schedule"]
    assert abs(f(0, 1.0, 100, 1000) - 0.01) < 1e-12, "step 0 of a 100-step warm-up: 1/100 of the peak"
    assert abs(f(99, 1.0, 100, 1000) - 1.0) < 1e-12, "the last warm-up step reaches the peak"
    assert abs(f(1000, 1.0, 100, 1000) - 0.1) < 1e-12, "at the end of the decay: final_frac × peak"
    assert abs(f(550, 1.0, 100, 1000) - 0.55) < 1e-12, "halfway through the cosine: the midpoint of peak and final, 0.55"

def check_real_run(ns):
    # The learning rates the recorder really used (logged every 25 steps) for "warm-up 100, cosine to 10%".
    run = next(r for r in runs if r["warmup"] == 100 and r["cosine"] and r["lr"] == 0.003)
    for row in run["log"]:
        got = ns["lr_schedule"](row["step"] - 1, run["lr"], run["warmup"], run["steps"])
        assert abs(got - row["lr"]) < 2e-6, f"step {row['step']}: the real run used lr {row['lr']}, your schedule gives {got:.6f}"
