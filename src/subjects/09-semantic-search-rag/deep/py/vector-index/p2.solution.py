import heapq

def search_layer(sim, eps, ef, links, keep=None):
    """One layer: (results as (sim, id) best first, comparisons). keep(i): may i be a result? (the walk still passes i)"""
    visited, n = set(eps), len(eps)
    C = sorted((-sim(e), -e) for e in eps)  # candidates to expand: a heap, best first
    W = sorted((sim(e), e) for e in eps if keep is None or keep(e))  # results: a heap, worst first, at most ef
    while C:
        s, c = (-x for x in heapq.heappop(C))
        if len(W) >= ef and s < W[0][0]:
            break
        for e in links[c]:
            if e in visited:
                continue
            visited.add(e)
            n += 1
            se = sim(e)
            if len(W) < ef or se > W[0][0]:
                heapq.heappush(C, (-se, -e))
                if keep is None or keep(e):
                    heapq.heappush(W, (se, e))
                    if len(W) > ef:
                        heapq.heappop(W)
    return sorted(W, reverse=True), n

def hnsw_search(g, qi, ef, k=10, keep=None):
    """Greedy (ef = 1) down the upper layers, then ef-wide on layer 0: (ids best first, comparisons)."""
    sim = lambda j: SIMS[qi][j]
    ep, n = [g["entry"]], 0
    for layer in range(len(g["links"]) - 1, 0, -1):
        W, c = search_layer(sim, ep, 1, g["links"][layer])
        ep, n = [W[0][1]], n + c
    W, c = search_layer(sim, ep, max(ef, k), g["links"][0], keep)
    return [e for _, e in W], n + c
