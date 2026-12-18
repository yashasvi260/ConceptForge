"""Builds Module 09's lesson data (src/subjects/09-semantic-search-rag/data/lesson.json) from squad.json.
Deterministic computation only, no models: judgments, a naive word-overlap ranker and its rankings.
   python3 -I scripts/make-m09-lesson-data.py
Standard library only, so the same tokeniser and ranker run unchanged in the browser exercises (Pyodide)."""
import json, math, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "src/subjects/09-semantic-search-rag/data"
squad = json.loads((DIR / "squad.json").read_text())
docs, queries = squad["docs"], squad["queries"]

# The tokeniser and stop list are part of the lesson: lesson 2 (BM25) reuses them.
STOP = set("a an the of in on at to for from by with and or is are was were be been do does did what which who whom whose when where why how that this these those it its as than into".split())
def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())
def content_words(text):
    return {t for t in tokens(text) if t not in STOP}

# Ties are common (scores are small whole numbers): break them by one fixed shuffle of the documents, the same for every
# query, so no ranker is helped by the order SQuAD lists paragraphs in.
TIEBREAK = list(range(len(docs)))
random.Random(9).shuffle(TIEBREAK)
POS = {d: i for i, d in enumerate(TIEBREAK)}

doc_words = [content_words(d["text"]) for d in docs]
def overlap_ranking(question):
    q = content_words(question)
    scores = [len(q & w) for w in doc_words]
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], POS[i]))
    return order, scores

def loose(q):
    """Other paragraphs that contain an answer's text: our looser, graded judgment (grade 1; the gold paragraph is 2)."""
    texts = {a["text"] for a in q["answers"]}
    return [i for i, d in enumerate(docs) if str(i) != q["doc"] and any(t in d["text"] for t in texts)]

rows = []
for q in queries:
    order, scores = overlap_ranking(q["question"])
    gold = int(q["doc"])
    rank = {d: r + 1 for r, d in enumerate(order)}
    l = loose(q)
    rows.append({
        "qid": q["qid"], "q": q["question"], "gold": gold, "answers": sorted({a["text"] for a in q["answers"]}),
        "loose": l, "goldRank": rank[gold], "looseRanks": sorted(rank[i] for i in l),
        "top": order[:10], "topScores": [scores[i] for i in order[:10]],
        "goldScore": scores[gold], "qWords": len(content_words(q["question"])),
        # For best- and worst-case tie-breaking: paragraphs scoring above the gold one, and level with it (gold included).
        "above": sum(1 for s in scores if s > scores[gold]), "tied": sum(1 for s in scores if s == scores[gold]),
    })

# ---- Lesson 2: BM25 (Lucene's idf, the classic (k1 + 1) tf factor; each distinct query term counted once). ----
# idf * (tf part), grouped like that everywhere (labs, exercises): exact ties then stay exact and the shuffle breaks them.
doc_tokens = [[t for t in tokens(d["text"]) if t not in STOP] for d in docs]
avgdl = sum(map(len, doc_tokens)) / len(docs)
index = {}  # term -> {doc: tf}
for i, toks in enumerate(doc_tokens):
    for t in toks:
        index.setdefault(t, {}).setdefault(i, 0)
        index[t][i] += 1
def idf(t):
    df = len(index.get(t, {}))
    return math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
def bm25_scores(question, k1=1.2, b=0.75):
    scores = [0.0] * len(docs)
    for t in sorted(content_words(question)):
        w = idf(t)
        for i, tf in index.get(t, {}).items():
            scores[i] += w * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc_tokens[i]) / avgdl)))
    return scores
def ranking(scores):
    return sorted(range(len(docs)), key=lambda i: (-scores[i], POS[i]))

K1S = [0, 0.25, 0.5, 0.75, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
BS = [0, 0.25, 0.5, 0.75, 1.0]
grid = []
for k1 in K1S:
    for b in BS:
        ranks = []
        for q in queries:
            sc = bm25_scores(q["question"], k1, b)
            g = int(q["doc"])
            ranks.append(1 + sum(1 for i, x in enumerate(sc) if x > sc[g] or (x == sc[g] and POS[i] < POS[g])))
        sm = lambda rs: {"hit1": sum(r == 1 for r in rs), "hit10": sum(r <= 10 for r in rs), "rr": round(sum(1 / r for r in rs), 6)}
        # Sums over the questions (divide by 250 or 500): half A is the first 250 in file order, half B the rest.
        grid.append({"k1": k1, "b": b, "all": sm(ranks), "A": sm(ranks[:250]), "B": sm(ranks[250:]), "ranks": ranks})

bm25_rows = []
for q in queries:
    sc = bm25_scores(q["question"])
    order = ranking(sc)
    g = int(q["doc"])
    bm25_rows.append({"goldRank": order.index(g) + 1, "top": order[:10], "topScores": [round(sc[i], 4) for i in order[:10]],
                      "tied": sum(1 for x in sc if x == sc[g])})

# A crude plural fix ("normans" -> "norman"), measured rather than assumed: the lesson reports it.
def strip_s(t):
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
s_tokens = [[strip_s(t) for t in toks] for toks in doc_tokens]
s_avg = sum(map(len, s_tokens)) / len(docs)
s_index = {}
for i, toks in enumerate(s_tokens):
    for t in toks:
        s_index.setdefault(t, {}).setdefault(i, 0)
        s_index[t][i] += 1
s_ranks = []
for q in queries:
    sc = [0.0] * len(docs)
    for t in sorted({strip_s(t) for t in content_words(q["question"])}):
        p = s_index.get(t, {})
        w = math.log(1 + (len(docs) - len(p) + 0.5) / (len(p) + 0.5))
        for i, tf in p.items():
            sc[i] += w * (tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(s_tokens[i]) / s_avg)))
    g = int(q["doc"])
    s_ranks.append(1 + sum(1 for i, x in enumerate(sc) if x > sc[g] or (x == sc[g] and POS[i] < POS[g])))

grid_ranks = {(g["k1"], g["b"]): g.pop("ranks") for g in grid}

# ---- Lesson 3: dense retrieval with all-MiniLM-L6-v2 (vectors from scripts/make-m09-embeddings.mjs). ----
# int8 codes, one scale per vector; cosine on re-normalised vectors needs no scale. Ties are practically absent, but
# the same shuffle breaks any, as for the other rankers.
import array, base64
emb = json.loads((DIR / "embeddings.json").read_text())
def decode(b64):
    codes = array.array("b", base64.b64decode(b64))
    dim = emb["dim"]
    rows = [codes[i:i + dim] for i in range(0, len(codes), dim)]
    return [[x / n for x in r] for r in rows for n in [math.sqrt(sum(x * x for x in r))]]
D_VEC, Q_VEC, N_VEC = decode(emb["docs"]), decode(emb["queries"]), decode(emb["noAnswer"])
def cosines(qv):
    return [sum(map(float.__mul__, qv, d)) for d in D_VEC]
dense_rows = []
for q, qv in zip(queries, Q_VEC):
    sc = cosines(qv)
    order = ranking(sc)
    g = int(q["doc"])
    ans = min(a["start"] for a in q["answers"])
    dense_rows.append({"goldRank": order.index(g) + 1, "top": order[:10], "topScores": [round(sc[i], 4) for i in order[:10]],
                       "goldScore": round(sc[g], 4),
                       # the gold paragraph is longer than the model reads and the answer starts past the cut
                       "unseen": ans >= emb["readChars"][g]})
no_answer = []
for q, qv in zip(squad["noAnswer"], N_VEC):
    sc = cosines(qv)
    order = ranking(sc)
    src = int(q["doc"])
    no_answer.append({"q": q["question"], "doc": src, "top": order[:3], "topScores": [round(sc[i], 4) for i in order[:3]],
                      "srcRank": order.index(src) + 1})
out = {
    "bm25": {"k1": 1.2, "b": 0.75, "avgdl": avgdl, "nTerms": len(index), "K1S": K1S, "BS": BS,
             "grid": grid, "rows": bm25_rows,
             "stripS": {"hit1": sum(r == 1 for r in s_ranks), "hit10": sum(r <= 10 for r in s_ranks), "rr": round(sum(1 / r for r in s_ranks), 6)}},
    "dense": {"model": emb["model"], "maxWordPieces": emb["maxWordPieces"], "docPieces": emb["docPieces"],
              "readChars": emb["readChars"], "rows": dense_rows, "noAnswer": no_answer},
    "source": squad["source"],
    "licence": squad["licence"],
    "stop": sorted(STOP),
    "tiebreakSeed": 9,
    "tiebreak": TIEBREAK,
    "nDocs": len(docs),
    "docs": [{"title": d["title"], "para": d["para"], "text": d["text"]} for d in docs],
    "queries": rows,
}
(DIR / "lesson.json").write_text(json.dumps(out, separators=(",", ":")))

# Summary to read before writing the lesson.
N = len(docs)
def summary(ranks):
    hit = lambda k: sum(r <= k for r in ranks) / len(ranks)
    return {"hit1": hit(1), "hit5": hit(5), "hit10": hit(10), "hit50": hit(50), "mrr": sum(1 / r for r in ranks) / len(ranks)}
print("docs", N, "queries", len(rows))
print("overlap", {k: round(v, 3) for k, v in summary([r["goldRank"] for r in rows]).items()})
H = sum(1 / i for i in range(1, N + 1))
print("random expected hit@10", round(10 / N, 4), "MRR", round(H / N, 4))
print("queries with loose docs", sum(bool(r["loose"]) for r in rows), "mean loose", round(sum(len(r["loose"]) for r in rows) / len(rows), 2))
print("gold tied with others", sum(r["tied"] > 1 for r in rows), "gold score 0", sum(r["goldScore"] == 0 for r in rows))
print("loose ranked above gold", sum(any(x < r["goldRank"] for x in r["looseRanks"]) for r in rows))
print("size KB", round((DIR / "lesson.json").stat().st_size / 1024))

b = [r["goldRank"] for r in out["bm25"]["rows"]]
print("bm25 default", {k: round(v, 3) for k, v in summary(b).items()})
print("bm25 gold tied", sum(r["tied"] > 1 for r in out["bm25"]["rows"]), "avgdl", round(avgdl, 1), "terms", len(index))
ov = [r["goldRank"] for r in rows]
print("bm25 better rank", sum(x < y for x, y in zip(b, ov)), "worse", sum(x > y for x, y in zip(b, ov)), "same", sum(x == y for x, y in zip(b, ov)))
print("hit1 discordant: bm25 only", sum(x == 1 and y != 1 for x, y in zip(b, ov)), "overlap only", sum(y == 1 and x != 1 for x, y in zip(b, ov)))
bestA = max(grid, key=lambda g: g["A"]["rr"])
print("best on A", bestA["k1"], bestA["b"], "A MRR", round(bestA["A"]["rr"] / 250, 3), "B MRR", round(bestA["B"]["rr"] / 250, 3),
      "| default B MRR", round(next(g for g in grid if g["k1"] == 1.2 and g["b"] == 0.75)["B"]["rr"] / 250, 3))

d = [r["goldRank"] for r in out["dense"]["rows"]]
print("dense", {k: round(v, 3) for k, v in summary(d).items()})
print("dense better rank", sum(x < y for x, y in zip(d, b)), "worse", sum(x > y for x, y in zip(d, b)),
      "| hit1 dense only", sum(x == 1 and y != 1 for x, y in zip(d, b)), "bm25 only", sum(y == 1 and x != 1 for x, y in zip(d, b)))
print("either in top 10", sum(x <= 10 or y <= 10 for x, y in zip(d, b)), "truncated docs", sum(p > 256 for p in emb["docPieces"]),
      "answers past the cut", sum(r["unseen"] for r in out["dense"]["rows"]))
