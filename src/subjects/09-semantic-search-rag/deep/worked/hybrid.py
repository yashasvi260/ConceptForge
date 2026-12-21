# Worked example for "Hybrid search": BM25 and dense scores on their own scales, three weighted sums and reciprocal
# rank fusion over the 500 questions, the weight chosen on half A and reported on half B, paired tests against BM25,
# RRF's k, and fusing only each ranker's top N. Every rank comes from scripts/make-m09-lesson-data.py.
import json, math
HY = DATA["m09"]["hybrid"]
R = HY["ranks"]
Q = 500
tables = {}

def table(caption, columns, rows):
    tables[caption] = rows

def median(xs):
    s = sorted(xs)
    return (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2

table("Two scores, two scales: each question's top score", ["ranker", "lowest", "median", "highest"], [
    ["BM25", round(min(HY["bm25Top"]), 2), round(median(HY["bm25Top"]), 2), round(max(HY["bm25Top"]), 2)],
    ["dense (cosine)", round(min(HY["denseTop"]), 3), round(median(HY["denseTop"]), 3), round(max(HY["denseTop"]), 3)],
])

def row(label, ranks):
    return [label, round(sum(r == 1 for r in ranks) / Q, 3), round(sum(r <= 10 for r in ranks) / Q, 3), round(sum(1 / r for r in ranks) / Q, 3)]
either = [min(b, d) for b, d in zip(R["bm25"], R["dense"])]
table("BM25, dense and four fusions (500 questions)", ["ranking", "hit@1", "hit@10", "MRR"], [
    row("BM25", R["bm25"]), row("dense", R["dense"]),
    row("raw scores, α = 0.5", R["raw"]), row("min-max, α = 0.5", R["minmax"]), row("z-score, α = 0.5", R["z"]),
    row("RRF, k = 60", R["rrf"]),
    row("the better of BM25 and dense, per question (a ceiling)", either),
])

alphas = HY["alphas"]
def mrr(n, i, half):
    return HY["sweep"][n][i][half][2] / 250
tuned = []
for n, label in [("raw", "raw scores"), ("minmax", "min-max"), ("z", "z-score")]:
    best = max(range(len(alphas)), key=lambda i: (mrr(n, i, "A"), -i))
    tuned.append([label, alphas[best], round(mrr(n, best, "A"), 3), round(mrr(n, best, "B"), 3), round(mrr(n, alphas.index(0.5), "B"), 3)])
b_half = lambda rs: round(sum(1 / r for r in rs[250:]) / 250, 3)
tuned.append(["BM25 alone", "-", round(sum(1 / r for r in R["bm25"][:250]) / 250, 3), b_half(R["bm25"]), "-"])
tuned.append(["RRF, k = 60", "-", round(sum(1 / r for r in R["rrf"][:250]) / 250, 3), b_half(R["rrf"]), "-"])
table("The weight chosen on half A, reported on half B (MRR, 250 questions each)", ["fusion", "best α on A", "MRR on A", "MRR on B", "MRR on B at α = 0.5"], tuned)

def exact_p(a, c):
    n, k = a + c, min(a, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
paired = []
for m, label in [("z", "z-score, α = 0.5"), ("minmax", "min-max, α = 0.5"), ("rrf", "RRF, k = 60")]:
    for k in (1, 10):
        a = sum(x <= k < y for x, y in zip(R[m], R["bm25"]))
        c = sum(y <= k < x for x, y in zip(R[m], R["bm25"]))
        paired.append([label, f"hit@{k}", a, c, float(f"{exact_p(a, c):.2g}")])
table("Paired against BM25: questions only one of the two gets right", ["fusion", "measure", "fusion only", "BM25 only", "exact McNemar p"], paired)

table("RRF's k (500 questions)", ["k", "hit@1", "hit@10", "MRR"],
      [[k, round(s["all"][0] / Q, 3), round(s["all"][1] / Q, 3), round(s["all"][2] / Q, 3)] for k, s in zip(HY["ks"], HY["rrfK"])])

depth = []
for m, label in [("minmax", "min-max, α = 0.5"), ("z", "z-score, α = 0.5"), ("rrf", "RRF, k = 60")]:
    for n, s in zip(HY["depths"], HY["depth"][m]):
        depth.append([label, n, round(s["all"][0] / Q, 3), round(s["all"][1] / Q, 3), round(s["all"][2] / Q, 3)])
table("Fusing only each ranker's top N", ["fusion", "N from each", "hit@1", "hit@10", "MRR"], depth)

print(json.dumps(tables, ensure_ascii=False))
