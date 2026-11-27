import math
import numpy as np
rows = DATA["train"]["objective"]["rows"]

def check_small(ns):
    got = ns["cross_entropy"]([[2.0, 1.0, 0.0]], [0])
    assert abs(got - 0.40761) < 1e-4, f"logits [2, 1, 0] with target 0: -ln(e²/(e²+e+1)) = 0.4076, got {got}"
    got = ns["cross_entropy"]([[2.0, 1.0, 0.0], [0.0, 0.0, 3.0]], [0, 2])
    assert abs(got - (0.40761 + 0.09492) / 2) < 1e-4, f"the loss is the MEAN over positions (0.2513), got {got}"

def check_uniform_and_huge(ns):
    got = ns["cross_entropy"](np.zeros((3, 50257)), [1, 2, 3])
    assert abs(got - math.log(50257)) < 1e-6, f"equal logits over GPT-2's vocabulary: ln 50,257 = 10.8249, got {got}"
    with np.errstate(all="ignore"):
        got = ns["cross_entropy"]([[1000.0, 0.0]], [1])
    assert abs(got - 1000.0) < 1e-6, f"logits [1000, 0], target 1: loss 1000 (subtract the max), got {got}"

def check_ignore(ns):
    a = ns["cross_entropy"]([[2.0, 1.0, 0.0], [9.0, -9.0, 0.0]], [0, -100])
    assert abs(a - 0.40761) < 1e-4, f"targets of -100 (padding) are left out of the mean, got {a}"

def check_gpt2(ns):
    # Two-way view of each real prediction: [the right token, everything else]. The loss only sees p(right token).
    logits = [[math.log(r["p_target"]), math.log(1 - r["p_target"])] for r in rows]
    got = ns["cross_entropy"](logits, [0] * len(rows))
    want = DATA["train"]["objective"]["hf_loss"]
    assert abs(got - want) < 1e-3, f"GPT-2's real loss on the sentence is {want}; got {got:.4f}"
