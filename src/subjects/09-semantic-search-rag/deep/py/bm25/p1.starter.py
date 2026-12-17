import math, re
STOP = set(DATA["stop"])

def tokens(text):
    """Lower-cased words, stop words removed, repeats KEPT (BM25 counts them)."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

DOCS = [tokens(d["text"]) for d in DATA["docs"]]
N = len(DOCS)

def build_index(docs):
    """term -> {doc index: how many times the term occurs in that doc}"""
    index = {}
    # TODO: one postings dict per term, counting occurrences
    return index

INDEX = build_index(DOCS)
AVGDL = sum(len(d) for d in DOCS) / N

def idf(term):
    """Lucene's idf: never negative, 0-ish for words in every document, high for rare ones."""
    return 1.0  # TODO: df = how many documents contain the term

print(len(INDEX), "terms; average length", round(AVGDL, 1))
print(INDEX.get("hobson"), round(idf("hobson"), 2), round(idf("world"), 2))
