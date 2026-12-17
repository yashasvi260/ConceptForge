def bm25_scores(question, k1=1.2, b=0.75):
    """One score per paragraph. Each distinct question word counts once; walk only that word's postings."""
    scores = [0.0] * N
    for t in sorted(set(tokens(question))):
        w = idf(t)
        for i, tf in INDEX.get(t, {}).items():
            norm = 1 - b + b * len(DOCS[i]) / AVGDL
            scores[i] += w * (tf * (k1 + 1) / (tf + k1 * norm))
    return scores

POS = {d: i for i, d in enumerate(DATA["tiebreak"])}

def rank(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], POS[i]))

s = bm25_scores("How did Hobson argue to rid the world of imperialism?")
print(rank(s)[:3], round(max(s), 2))
