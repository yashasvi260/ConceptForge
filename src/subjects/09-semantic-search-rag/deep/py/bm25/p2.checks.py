G = DATA["bm25"]
Q = DATA["queries"]

def check_hobson(ns):
    q = next(q for q in Q if q["q"].startswith("How did Hobson argue"))
    s = ns["bm25_scores"](q["q"])
    assert abs(s[q["gold"]] - 13.54) < 0.01, f"the gold paragraph scores 13.54 for the Hobson question, got {s[q['gold']]:.2f}"
    assert abs(s[q["top"][0]] - 7.55) < 0.01, f"word overlap's top pick scores only 7.55, got {s[q['top'][0]]:.2f}"

def check_top10(ns):
    for q, row in list(zip(Q, G["rows"]))[:40]:
        got = ns["rank"](ns["bm25_scores"](q["q"]))[:10]
        assert got == row["top"], f"top 10 for {q['q']!r} should be {row['top']}, got {got}"

def check_k1_zero(ns):
    q = next(q for q in Q if q["q"].startswith("How did Hobson argue"))
    s = ns["bm25_scores"](q["q"], k1=0, b=0.75)
    want = ns["idf"]("hobson") + ns["idf"]("imperialism") + ns["idf"]("world")
    assert abs(s[q["gold"]] - want) < 1e-9, f"k1 = 0 ignores how often a word occurs: the gold scores the sum of its matched idfs, {want:.3f}, got {s[q['gold']]}"
