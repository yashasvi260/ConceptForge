import math
Q = {q["q"]: q for q in DATA["queries"]}
WARSAW = Q["What year did King Sigismund III Vasa move his court to Warsaw?"]

def check_dcg(ns):
    got = ns["dcg"]([3, 2, 0, 1])
    want = 3 + 2 / math.log2(3) + 1 / math.log2(5)
    assert abs(got - want) < 1e-9, f"3/log2(2) + 2/log2(3) + 0 + 1/log2(5) = {want:.4f}, got {got}"

def check_small(ns):
    got = ns["ndcg_at_k"](["d3", "d7", "d1"], {"d7": 2, "d3": 1, "d8": 1}, 3)
    want = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3) + 1 / math.log2(4))
    assert abs(got - want) < 1e-9, f"the ideal ranking uses ALL judged documents, d8 included: expected {want:.4f}, got {got}"
    assert ns["ndcg_at_k"](["d1"], {"d7": 2}, 1) == 0, "nothing relevant in the top k: nDCG 0"
    assert abs(ns["ndcg_at_k"](["d7", "d3"], {"d7": 2, "d3": 1}, 2) - 1) < 1e-9, "the ideal order scores exactly 1"

def check_warsaw(ns):
    grades = {WARSAW["gold"]: 2, **{d: 1 for d in WARSAW["loose"]}}
    got = ns["ndcg_at_k"](WARSAW["top"], grades, 10)
    assert abs(got - 0.7225) < 1e-3, f"the Warsaw question, graded (gold 2, answer-holding paragraphs 1): expected 0.7225, got {got:.4f}"
