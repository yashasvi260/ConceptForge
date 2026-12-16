# Worked example for "What search is measured on": one question's ranking under the naive word-overlap ranker
# (scripts/make-m09-lesson-data.py), scored two ways, then four rankers on all 500 questions.
import json, math
D = DATA["m09"]
docs, qs, N = D["docs"], D["queries"], D["nDocs"]
name = lambda i: f"{docs[i]['title']} ¶{docs[i]['para'] + 1}"
w = next(q for q in qs if q["q"].startswith("What year did King Sigismund"))
grade = lambda i: 2 if i == w["gold"] else 1 if i in w["loose"] else 0
judged = {0: "no", 1: "holds “1596”", 2: "gold"}
top5 = [[r, name(i), s, "relevant" if i == w["gold"] else "not relevant", judged[grade(i)]]
        for r, (i, s) in enumerate(zip(w["top"][:5], w["topScores"][:5]), start=1)]

# Metrics for one question from the ranks of its judged paragraphs.
def metrics(ranks_grades, k=10):
    ranks = sorted(r for r, _ in ranks_grades)
    rel = len(ranks)
    ap = sum((j + 1) / r for j, r in enumerate(ranks)) / rel
    dcg = sum(g / math.log2(r + 1) for r, g in ranks_grades if r <= k)
    ideal = sum(g / math.log2(j + 2) for j, g in enumerate(sorted((g for _, g in ranks_grades), reverse=True)[:k]))
    return [int(ranks[0] == 1), round(sum(r <= 10 for r in ranks) / rel, 3), round(sum(r <= 10 for r in ranks) / 10, 3),
            round(1 / ranks[0], 3), round(ap, 3), round(dcg / ideal, 3)]
strict = metrics([(w["goldRank"], 1)])
graded = metrics([(w["goldRank"], 2)] + [(r, 1) for r in w["looseRanks"]])
names = ["hit@1", "recall@10", "precision@10", "reciprocal rank", "average precision", "nDCG@10"]
one = [[n, a, b] for n, a, b in zip(names, strict, graded)]

# Four rankers, judged by the gold paragraph only.
def summary(ranks):
    n = len(ranks)
    return [round(sum(r == 1 for r in ranks) / n, 3), round(sum(r <= 10 for r in ranks) / n, 3),
            round(sum(1 / r for r in ranks) / n, 3), round(sum(1 / math.log2(r + 1) for r in ranks if r <= 10) / n, 3)]
H = sum(1 / r for r in range(1, N + 1))
rand = [round(1 / N, 3), round(10 / N, 3), round(H / N, 3), round(sum(1 / math.log2(r + 1) for r in range(1, 11)) / N, 3)]
rankers = [
    ["random order (expected)", *rand],
    ["word overlap, ties broken against the gold", *summary([q["above"] + q["tied"] for q in qs])],
    ["word overlap, ties by a fixed shuffle", *summary([q["goldRank"] for q in qs])],
    ["word overlap, ties broken for the gold", *summary([q["above"] + 1 for q in qs])],
    ["oracle (gold always first)", 1.0, 1.0, 1.0, 1.0],
]
print(json.dumps({"The word-overlap ranking for one question (top 5 of 343)": top5,
                  "One question, scored with two judgments": one,
                  "Five rankings of the 500 questions, judged by the gold paragraph": rankers}, ensure_ascii=False))
