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

out = {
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
