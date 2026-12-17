# Worked example for "BM25": one question's term weights, then word overlap → BM25 one idea at a time on the 500
# questions, tuning k1 and b on one half and reporting the other, and a paired comparison with lesson 1's ranker.
import json, math, re
D = DATA["m09"]
docs, qs, N, G = D["docs"], D["queries"], D["nDocs"], D["bm25"]
STOP = set(D["stop"])
toks = [[t for t in re.findall(r"[a-z0-9]+", d["text"].lower()) if t not in STOP] for d in docs]
avgdl = sum(map(len, toks)) / N
df = {}
for ts in toks:
    for t in set(ts):
        df[t] = df.get(t, 0) + 1
idf = lambda t: math.log(1 + (N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
def weight(t, i, k1=1.2, b=0.75):
    tf = toks[i].count(t)
    return idf(t) * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks[i]) / avgdl)))
name = lambda i: f"{docs[i]['title']} ¶{docs[i]['para'] + 1}"

q = next(q for q in qs if q["q"].startswith("How did Hobson argue"))
gold, other = q["gold"], q["top"][0]
terms = sorted({t for t in re.findall(r"[a-z0-9]+", q["q"].lower()) if t not in STOP})
one = [[t, df.get(t, 0), round(idf(t), 2), toks[gold].count(t), round(weight(t, gold), 2), toks[other].count(t), round(weight(t, other), 2)] for t in terms]
one.append([f"total (length {len(toks[gold])} vs {len(toks[other])} words; average {avgdl:.1f})", "", "", "", round(sum(weight(t, gold) for t in terms), 2), "", round(sum(weight(t, other) for t in terms), 2)])

def row(label, hit1, hit10, rr, n=500):
    return [label, round(hit1 / n, 3), round(hit10 / n, 3), round(rr / n, 3)]
cell = lambda k1, b: next(g for g in G["grid"] if g["k1"] == k1 and g["b"] == b)
ov = [x["goldRank"] for x in qs]
steps = [
    row("word overlap (lesson 1)", sum(r == 1 for r in ov), sum(r <= 10 for r in ov), sum(1 / r for r in ov)),
    row("+ idf: rare words count more (k1 = 0)", *cell(0, 0)["all"].values()),
    row("+ term frequency, saturating (k1 = 1.2, b = 0)", *cell(1.2, 0)["all"].values()),
    row("+ length normalisation (k1 = 1.2, b = 0.75): BM25", *cell(1.2, 0.75)["all"].values()),
    row("BM25 + a crude plural fix (strip a final s)", *G["stripS"].values()),
]

best = max(G["grid"], key=lambda g: g["A"]["rr"])
worst = min(G["grid"], key=lambda g: g["A"]["rr"])
half = lambda g: [f"k1 = {g['k1']:g}, b = {g['b']:g}", round(g["A"]["rr"] / 250, 3), round(g["B"]["rr"] / 250, 3)]
tune = [["defaults " + half(cell(1.2, 0.75))[0], *half(cell(1.2, 0.75))[1:]], ["best on half A: " + half(best)[0], *half(best)[1:]], ["worst on half A: " + half(worst)[0], *half(worst)[1:]]]

bm = [r["goldRank"] for r in G["rows"]]
only_bm = sum(b == 1 and o != 1 for b, o in zip(bm, ov))
only_ov = sum(o == 1 and b != 1 for b, o in zip(bm, ov))
n = only_bm + only_ov
p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(only_bm, only_ov) + 1)) / 2 ** n)
paired = [
    ["gold ranked higher by BM25", sum(b < o for b, o in zip(bm, ov))],
    ["gold ranked higher by word overlap", sum(o < b for b, o in zip(bm, ov))],
    ["same rank", sum(o == b for b, o in zip(bm, ov))],
    ["right at rank 1 only with BM25", only_bm],
    ["right at rank 1 only with word overlap", only_ov],
    ["exact McNemar p for hit@1", f"{p:.1e}"],
]
print(json.dumps({"BM25 weights for one question: the gold paragraph and word overlap's top pick": one,
                  "From word overlap to BM25, one idea at a time (500 questions)": steps,
                  "Tune on half A, report on half B (MRR, 250 questions each)": tune,
                  "BM25 against word overlap, question by question": paired}, ensure_ascii=False))
