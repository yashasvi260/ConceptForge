# Worked example for "Vector indexes": what exact search costs, an HNSW graph over the 343 paragraphs measured against
# exact search (recall@10 and comparisons per question), what the graph looks like, and three ways to filter.
# Everything comes from scripts/make-m09-lesson-data.py, which built the graphs and ran every search.
import json
IX = DATA["m09"]["index"]
Q = 500
tables = {}

def table(caption, columns, rows):
    tables[caption] = rows

cost = []
for label, n in [("our 343 paragraphs", 343), ("1 million chunks", 10**6), ("10 million chunks", 10**7), ("100 million chunks", 10**8)]:
    cost.append([label, f"{n * 384 * 4 / 1e9:.3g} GB" if n >= 10**6 else f"{n * 384 * 4 / 1e6:.2f} MB", f"{n * 384:,}"])
table("What exact search costs (384 float32 numbers per vector)", ["collection", "vectors in memory", "multiply-adds per question"], cost)

sweep = {int(M): rows for M, rows in IX["sweep"].items()}
pick = [(2, 10), (2, 128), (4, 10), (4, 32), (8, 10), (8, 16), (8, 32), (8, 64), (8, 128), (16, 10), (16, 32)]
rows = [["exact search", "-", 1.0, 343, round(IX["exactGoldHits"] / Q, 3)]]
for M, ef in pick:
    _, hits, comps, gold = next(r for r in sweep[M] if r[0] == ef)
    rows.append([f"HNSW, M = {M}", ef, round(hits / (10 * Q), 3), round(comps / Q), round(gold / Q, 3)])
table("HNSW against exact search (500 questions, top 10)", ["search", "ef", "recall@10 against exact", "comparisons per question", "gold paragraph in top 10"], rows)

shape = []
for M in IX["Ms"]:
    g = IX["graphs"][str(M)]
    deg = [len(l) for l in g["links"][0]]
    shape.append([M, len(g["links"]), round(sum(deg) / len(deg), 1), max(deg), f"{IX['greedyTop1'][str(M)]} of 500"])
table("The graphs: layers, links, and greedy search alone", ["M", "layers", "mean links on layer 0", "most links on layer 0", "greedy (ef = 1) finds the nearest"], shape)

LABEL = {"pre": "pre-filter: exact search of the allowed", "post": "post-filter: search, then drop",
         "keep": "walk through all, keep the allowed", "drop": "walk only the allowed"}
FNAME = {"article": "the question's own article (about 10%)", "random10": "a random 10%", "random3": "a random 3%"}
filt = []
for f in ["article", "random10", "random3"]:
    for mode, ef in [("pre", "10"), ("post", "10"), ("post", "100"), ("keep", "10"), ("drop", "10")]:
        ret, found, comps = IX["filters"][f][ef][mode]
        filt.append([FNAME[f], LABEL[mode], "-" if mode == "pre" else int(ef), round(ret / Q, 2), round(found / (10 * Q), 3), round(comps / Q)])
table("Filtered search (M = 8, top 10 allowed)", ["filter", "method", "ef", "results returned", "recall@10 against exact", "comparisons per question"], filt)

print(json.dumps(tables, ensure_ascii=False))
