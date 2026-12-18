# Worked example for "Chunking": the 10 articles as long documents, cut by different chunkers. A chunk is a hit when
# it holds a whole answer at its position. Compares settings by hit@5 and by hits within a word budget, and pairs two.
import json, math
D = DATA["m09"]
C = D["chunking"]
S = {s["id"]: s for s in C["settings"]}
B = C["budgets"]
n = len(D["queries"])
hit_at = lambda rows, k: round(sum(0 < r[0] <= k for r in rows) / n, 3)
within = lambda rows, words: round(sum(r[1 + B.index(words)] for r in rows) / n, 3)

a = S["article"]
article = [
    ["right article ranked 1st (10 to choose from)", hit_at(a["bm25"], 1), hit_at(a["dense"], 1)],
    ["answer within 1,024 words passed on", within(a["bm25"], 1024), within(a["dense"], 1024)],
]

LABEL = {"fixed": lambda s: f"{s['size']} words, {int(s['overlap'] * 100)}% overlap", "sentences": lambda s: f"sentences, up to {s['size']} words",
         "paragraphs": lambda s: "SQuAD's paragraphs", "articles": lambda s: "whole articles"}
label = lambda s: LABEL[s["kind"]](s)
shape = [[label(S[i]), S[i]["nChunks"], S[i]["meanWords"], S[i]["cut"], S[i]["overModel"]]
         for i in ["fixed-32-0", "fixed-32-50", "fixed-64-0", "fixed-64-25", "fixed-128-0", "fixed-256-0", "sent-64", "sent-128", "para", "article"]]

KEY = ["fixed-32-0", "fixed-32-50", "fixed-64-0", "fixed-64-25", "fixed-128-0", "fixed-128-25", "fixed-256-0", "fixed-256-25", "sent-64", "sent-128", "para"]
compare = [[label(S[i]), hit_at(S[i]["bm25"], 5), hit_at(S[i]["dense"], 5), within(S[i]["bm25"], 512), within(S[i]["dense"], 512)] for i in KEY]

titles = []
for i in C["titled"]:
    for t in (False, True):
        s = S[i + ("+title" if t else "")]
        titles.append([label(s) + (", title in front" if t else ""), round(sum(1 / r[0] for r in s["dense"] if r[0]) / n, 3), within(s["dense"], 512)])

def pair(i, j, words=512):
    x = [r[1 + B.index(words)] for r in S[i]["dense"]]
    y = [r[1 + B.index(words)] for r in S[j]["dense"]]
    a_ = sum(p and not q for p, q in zip(x, y))
    b_ = sum(q and not p for p, q in zip(x, y))
    m = a_ + b_
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(a_, b_) + 1)) / 2 ** m)
    return [f"{label(S[i])} against {label(S[j])}", a_, b_, f"{p:.2g}"]
paired = [pair("fixed-64-25", "fixed-64-0"), pair("fixed-64-25", "para"), pair("fixed-64-25", "fixed-256-0")]

print(json.dumps({"One vector per article": article,
                  "What each chunker produces": shape,
                  "Hit@5 against hits within a 512-word budget": compare,
                  "The article title in front of each chunk (dense)": titles,
                  "Paired at a 512-word budget (dense): answer found by one setting only": paired}, ensure_ascii=False))
