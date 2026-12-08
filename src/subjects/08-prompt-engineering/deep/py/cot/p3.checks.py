GSM = DATA["gsm8k"]["test"]

def check_toy(ns):
    c = ns["check_steps"]
    assert c("Joe throws 3 * 25 = 85 punches.") == [("3 * 25 = 85", False)], c("Joe throws 3 * 25 = 85 punches.")
    assert c("Paul runs 16 x .75 = 12 miles, then $1,200 / 4 = $300.") == [("16 x .75 = 12", True), ("$1,200 / 4 = $300", True)], "x is multiplication; $ and thousands commas are not part of the value"
    assert c("He has 5+3=8 and 8*2=16.") == [("5+3=8", True), ("8*2=16", True)], "a full stop after the result"
    assert c("so 40%*$100,000 = $40,000") == [("40%*$100,000 = $40,000", True)], "% as a share: 0.4 × 100,000"
    assert c("together 45 + 21 + 28 = 94%") == [("45 + 21 + 28 = 94%", True)], "% as percentage points: 45 + 21 + 28 = 94"
    assert c("3 x 0.1 = 0.3") == [("3 x 0.1 = 0.3", True)], "floats: 3 * 0.1 is 0.30000000000000004, so allow a tiny error"
    assert c("24 feet/story * 3 stories = 72 feet") == [], "units between the numbers: not checked"

def check_real(ns):
    steps = [ns["check_steps"](p["solution"]) for p in GSM]
    flat = [ok for s in steps for _, ok in s]
    assert len(flat) == 545 and all(flat), f"545 steps checked in the reference solutions, all right; got {len(flat)}, {flat.count(False)} wrong"
    assert sum(bool(s) for s in steps) == 169, "169 of the 200 solutions have a step this pattern can check"
