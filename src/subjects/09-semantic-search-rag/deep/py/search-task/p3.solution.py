import re
STOP = set(DATA["stop"])
POS = {d: i for i, d in enumerate(DATA["tiebreak"])}  # one fixed shuffle of the paragraphs, used to break ties

def content_words(text):
    """Distinct lower-cased words, stop words removed."""
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP}

DOC_WORDS = [content_words(d["text"]) for d in DATA["docs"]]

def rank_overlap(question):
    """Every paragraph index, best first: most distinct question words shared, ties broken by POS."""
    q = content_words(question)
    scores = [len(q & w) for w in DOC_WORDS]
    return sorted(range(len(scores)), key=lambda i: (-scores[i], POS[i]))

def evaluate(k):
    """Mean recall@k and MRR of the overlap ranker over every question, judged by its gold paragraph only."""
    rec = rr = 0.0
    for q in DATA["queries"]:
        ranking = rank_overlap(q["q"])
        rec += recall_at_k(ranking, {q["gold"]}, k)
        rr += reciprocal_rank(ranking, {q["gold"]})
    return rec / len(DATA["queries"]), rr / len(DATA["queries"])

print(rank_overlap("What year did King Sigismund III Vasa move his court to Warsaw?")[:5])
print(evaluate(10))
