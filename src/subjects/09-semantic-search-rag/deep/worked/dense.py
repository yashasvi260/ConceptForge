# Worked example for "Dense retrieval": MiniLM against BM25 on the same 500 questions, question by question; where
# each wins; what the top score says about unanswerable questions; and what the 256-word-piece limit cuts off.
import json, math, re
D = DATA["m09"]
docs, qs, R = D["docs"], D["queries"], D["dense"]
STOP = set(D["stop"])
words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP}
name = lambda i: f"{docs[i]['title']} ¶{docs[i]['para'] + 1}"
dn = [r["goldRank"] for r in R["rows"]]
bm = [r["goldRank"] for r in D["bm25"]["rows"]]
ov = [q["goldRank"] for q in qs]
n = len(qs)

def row(label, ranks):
    return [label, round(sum(r == 1 for r in ranks) / n, 3), round(sum(r <= 10 for r in ranks) / n, 3), round(sum(1 / r for r in ranks) / n, 3)]
overall = [row("word overlap (lesson 1)", ov), row("BM25 (lesson 2)", bm), row("dense: all-MiniLM-L6-v2, cosine", dn),
           row("the better of BM25 and dense, per question (not a real ranker)", [min(a, b) for a, b in zip(bm, dn)])]

# The questions where the two disagree most, each way (ties in the gap broken by file order).
gap = sorted(range(n), key=lambda i: dn[i] - bm[i])
pick = gap[:3] + gap[::-1][:3]
examples = [[qs[i]["q"], name(qs[i]["gold"]), bm[i], dn[i]] for i in pick]

only_dn = sum(d == 1 and b != 1 for d, b in zip(dn, bm))
only_bm = sum(b == 1 and d != 1 for d, b in zip(dn, bm))
m = only_dn + only_bm
p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(only_dn, only_bm) + 1)) / 2 ** m)
paired = [
    ["gold ranked higher by dense", sum(d < b for d, b in zip(dn, bm))],
    ["gold ranked higher by BM25", sum(b < d for d, b in zip(dn, bm))],
    ["same rank", sum(b == d for d, b in zip(dn, bm))],
    ["right at rank 1 only with dense", only_dn],
    ["right at rank 1 only with BM25", only_bm],
    ["exact McNemar p for hit@1", f"{p:.1e}"],
]

# Where each wins: how many of the question's words appear in its gold paragraph, and whether it contains a digit.
share = [len(words(q["q"]) & words(docs[q["gold"]]["text"])) / max(1, len(words(q["q"]))) for q in qs]
def group(label, idx):
    mrr = lambda ranks: round(sum(1 / ranks[i] for i in idx) / len(idx), 3)
    return [label, len(idx), mrr(bm), mrr(dn)]
where = [
    group("under 1/3 of its words are in the gold paragraph", [i for i in range(n) if share[i] < 1 / 3]),
    group("1/3 to 2/3", [i for i in range(n) if 1 / 3 <= share[i] < 2 / 3]),
    group("2/3 or more", [i for i in range(n) if share[i] >= 2 / 3]),
    group("question contains a number", [i for i in range(n) if re.search(r"\d", qs[i]["q"])]),
]

# Unanswerable questions: dense search still returns a top paragraph, with a score.
top_a = sorted(r["topScores"][0] for r in R["rows"])
top_u = sorted(r["topScores"][0] for r in R["noAnswer"])
pct = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
auc = sum((a > u) + 0.5 * (a == u) for a in top_a for u in top_u) / (len(top_a) * len(top_u))
cut = pct(top_u, 0.5)  # refuses half of the unanswerable questions
unans = [
    ["median top cosine, answerable questions", round(pct(top_a, 0.5), 3)],
    ["median top cosine, unanswerable questions", round(pct(top_u, 0.5), 3)],
    ["unanswerable: the paragraph it was written from ranks 1st", f"{sum(r['srcRank'] == 1 for r in R['noAnswer'])} of {len(top_u)}"],
    [f"refuse below {cut:.3f} (half the unanswerable): answerable refused too", f"{sum(a < cut for a in top_a)} of {len(top_a)}"],
    ["chance that an answerable question's top score beats an unanswerable one's (AUC)", round(auc, 3)],
]

long_docs = [i for i, p in enumerate(R["docPieces"]) if p > R["maxWordPieces"]]
hit = [i for i in range(n) if qs[i]["gold"] in long_docs]
trunc = [
    ["paragraphs longer than 256 word pieces", f"{len(long_docs)} of {len(docs)}"],
    ["longest paragraph, word pieces", max(R["docPieces"])],
    ["questions whose gold paragraph is cut", len(hit)],
    ["… whose answer starts after the cut", sum(R["rows"][i]["unseen"] for i in hit)],
    ["MRR on those questions: BM25 / dense", f"{sum(1 / bm[i] for i in hit) / len(hit):.3f} / {sum(1 / dn[i] for i in hit) / len(hit):.3f}"],
]
print(json.dumps({"Dense against BM25 on 500 questions": overall,
                  "Where the two disagree most": examples,
                  "Dense against BM25, question by question": paired,
                  "Who wins where (MRR)": where,
                  "Unanswerable questions still get an answer": unans,
                  "What the 256-word-piece limit cuts": trunc}, ensure_ascii=False))
