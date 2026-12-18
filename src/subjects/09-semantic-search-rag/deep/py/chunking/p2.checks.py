S = {s["id"]: s for s in DATA["chunking"]["settings"]}

def check_counts(ns):
    for sid in ["sent-64", "sent-128", "sent-256"]:
        s = S[sid]
        n = sum(len(ns["sentence_chunks"](ns["ARTICLES"][t], s["size"])) for t in ns["TITLES"])
        assert n == s["nChunks"], f"{sid}: {s['nChunks']} chunks over the 10 articles, got {n}"

def check_whole_sentences(ns):
    t = ns["ARTICLES"]["Prime number"]
    starts = {s for s, _ in ns["sentences"](t)}
    ends = {e for _, e in ns["sentences"](t)}
    for s, e in ns["sentence_chunks"](t, 64):
        assert s in starts and e in ends, "a chunk must start and end on sentence boundaries"

def check_size(ns):
    t = ns["ARTICLES"]["Normans"]
    for s, e in ns["sentence_chunks"](t, 64):
        inner = [x for x in ns["sentences"](t) if s <= x[0] and x[1] <= e]
        assert len(t[s:e].split()) <= 64 or len(inner) == 1, "only a single sentence may be longer than the limit"

def check_no_cuts(ns):
    chunks = [(a, s, e) for a, t in enumerate(ns["TITLES"]) for s, e in ns["sentence_chunks"](ns["ARTICLES"][t], 128)]
    cut = sum(not any(ns["contains"](c, spans) for c in chunks) for spans in ns["GOLD"])
    assert cut == 0, f"no answer here crosses a sentence boundary, so none should be cut; got {cut}"
