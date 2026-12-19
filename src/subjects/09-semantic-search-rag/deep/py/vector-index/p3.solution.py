TITLES = [d["title"] for d in DATA["docs"]]
SETS = IX["filterSets"]  # a fixed random 10% ("random10") and 3% ("random3") of the paragraphs

def allowed_for(name, qi):
    """The paragraphs a filter lets through for question qi: its gold paragraph's article, or a fixed random set."""
    if name == "article":
        return {j for j, t in enumerate(TITLES) if t == TITLES[GOLD[qi]]}
    return set(SETS[name])

def pre_filter(qi, allowed, ef):
    """Exact search over the allowed paragraphs only: (top 10, comparisons). ef is unused."""
    return exact(qi, allowed=allowed)

def post_filter(qi, allowed, ef):
    """Search the graph (M = 8) as if there were no filter, then drop what isn't allowed: (up to 10 ids, comparisons)."""
    ids, n = hnsw_search(G[8], qi, ef)
    return [i for i in ids if i in allowed][:10], n

def walk_filter(qi, allowed, ef):
    """Search the graph (M = 8) walking through every paragraph but keeping only allowed ones: (top 10, comparisons)."""
    ids, n = hnsw_search(G[8], qi, ef, keep=lambda i: i in allowed)
    return ids[:10], n

def summary(method, name, ef):
    """Over the 500 questions, summed: [results returned, of the exact filtered top 10, comparisons]."""
    out = [0, 0, 0]
    for qi in range(500):
        allowed = allowed_for(name, qi)
        ids, n = method(qi, allowed, ef)
        out = [out[0] + len(ids), out[1] + len(set(ids) & set(exact(qi, allowed=allowed)[0])), out[2] + n]
    return out

for m in (pre_filter, post_filter, walk_filter):
    print(m.__name__, [x / 500 for x in summary(m, "random10", 10)])
