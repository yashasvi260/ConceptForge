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
    for i, toks in enumerate(docs):
        for t in toks:
            postings = index.setdefault(t, {})
            postings[i] = postings.get(i, 0) + 1
    return index

INDEX = build_index(DOCS)
AVGDL = sum(len(d) for d in DOCS) / N

def idf(term):
    """Lucene's idf: never negative, 0-ish for words in every document, high for rare ones."""
    df = len(INDEX.get(term, {}))
    return math.log(1 + (N - df + 0.5) / (df + 0.5))

print(len(INDEX), "terms; average length", round(AVGDL, 1))
print(INDEX["hobson"], round(idf("hobson"), 2), round(idf("world"), 2))
