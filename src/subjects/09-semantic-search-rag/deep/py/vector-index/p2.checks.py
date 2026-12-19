IX = DATA["index"]

def sweep(ns, M, ef):
    hits = comps = gold = 0
    for qi in range(500):
        ids, n = ns["hnsw_search"](ns["G"][M], qi, ef)
        truth = ns["exact"](qi)[0]
        hits += len(set(ids[:10]) & set(truth))
        comps += n
        gold += ns["GOLD"][qi] in ids[:10]
    return [ef, hits, comps, gold]

def check_toy(ns):
    # A path 0 - 1 - 2 - 3 - 4 with similarity rising along it: the walk must reach the far end.
    links = [[1], [0, 2], [1, 3], [2, 4], [3]]
    W, n = ns["search_layer"](lambda i: i / 10, [0], 1, links)
    assert W and W[0][1] == 4, f"following ever-better neighbours from 0 reaches 4; got {W}"
    assert n == 5, f"five paragraphs scored (the entry point counts), got {n}"
    W, n = ns["search_layer"](lambda i: [0.5, 0.1, 0.2, 0.3, 0.9][i], [0], 1, links)
    assert W[0][1] == 0 and n == 2, f"with ef = 1 the walk stops when every neighbour is worse (a local optimum); got {W}, {n}"
    W, n = ns["search_layer"](lambda i: [0.5, 0.1, 0.2, 0.3, 0.9][i], [0], 5, links)
    assert W[0][1] == 4, "with a wider ef the walk goes through the dip and finds 4"

def check_sweep(ns):
    for M, ef in [(8, 10), (8, 32), (4, 16)]:
        want = next(r for r in IX["sweep"][str(M)] if r[0] == ef)
        got = sweep(ns, M, ef)
        assert got[2] == want[2], f"M={M}, ef={ef}: {want[2]} comparisons over the 500 questions, got {got[2]}"
        assert got == want, f"M={M}, ef={ef}: expected [ef, of the exact top 10 found, comparisons, gold in the top 10] = {want}, got {got}"

def check_keep(ns):
    odd = lambda i: i % 2 == 1
    ids, _ = ns["hnsw_search"](ns["G"][8], 0, 10, keep=odd)
    assert len(ids) == 10 and all(odd(i) for i in ids), f"with keep, every result passes it and there are still ten; got {ids}"
