import math
G = DATA["bm25"]

def check_index(ns):
    idx = ns["build_index"]([["a", "b", "a"], ["b", "c"]])
    assert idx == {"a": {0: 2}, "b": {0: 1, 1: 1}, "c": {1: 1}}, f"two tiny docs: expected term frequencies per doc, got {idx}"
    assert len(ns["INDEX"]) == G["nTerms"], f"the 343 paragraphs have {G['nTerms']} distinct terms, got {len(ns['INDEX'])}"
    gold = next(q for q in DATA["queries"] if q["q"].startswith("How did Hobson argue"))["gold"]
    got = ns["INDEX"].get("hobson", {})
    assert len(got) == 3 and got.get(gold) == 3, f"hobson is in 3 paragraphs, 3 times in the Hobson question's gold paragraph; got {got}"
    assert abs(ns["AVGDL"] - G["avgdl"]) < 1e-9, f"average paragraph length should be {G['avgdl']:.2f} words, got {ns['AVGDL']}"

def check_idf(ns):
    got = ns["idf"]("hobson")
    want = math.log(1 + (343 - 3 + 0.5) / (3 + 0.5))
    assert abs(got - want) < 1e-9, f"hobson is in 3 of 343 paragraphs: idf = ln(1 + 340.5 / 3.5) = {want:.3f}, got {got}"
    assert ns["idf"]("world") < ns["idf"]("hobson"), "a common word (world, 44 paragraphs) must weigh less than a rare one"
    assert ns["idf"]("independance") > ns["idf"]("hobson"), "a word in no paragraph gets the highest idf (it simply never matches)"
    assert ns["idf"]("warsaw") > 0, "Lucene's idf is never negative"
