J = DATA["name_sims"]["judges"]

def check_toy(ns):
    S = [[0.9, 0.2, 0.1], [0.5, 0.4, 0.3], [0.1, 0.6, 0.7]]
    r = [int(x) for x in ns["ranks"](S)]
    assert r == [1, 2, 1], f"row 1's own intent (0.4) is beaten by 0.5 only, so rank 2: got {r}"
    hits, mean_rank, own = ns["summary"](S)
    assert (hits, round(mean_rank, 4), round(own, 4)) == (2, 1.3333, 0.6667), f"expected (2, 1.3333, 0.6667), got {(hits, mean_rank, own)}"

def check_recorded(ns):
    hits = {s: ns["summary"](M)[0] for s, M in J["minilm"]["sims"].items()}
    want = {"gemma_keywords": 15, "gemma_docs": 15, "gemma_both": 15, "flan": 9, "ctfidf5": 16, "keybert5": 8}
    assert hits == want, f"top-1 matches per description with the MiniLM judge: want {want}, got {hits}"
