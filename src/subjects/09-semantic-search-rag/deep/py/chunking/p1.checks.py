S = {s["id"]: s for s in DATA["chunking"]["settings"]}

def check_counts(ns):
    for sid in ["fixed-32-0", "fixed-64-25", "fixed-128-50", "fixed-256-0"]:
        s = S[sid]
        n = sum(len(ns["fixed_chunks"](ns["ARTICLES"][t], s["size"], s["overlap"])) for t in ns["TITLES"])
        assert n == s["nChunks"], f"{sid}: {s['nChunks']} chunks over the 10 articles, got {n}"

def check_cover(ns):
    t = ns["ARTICLES"]["Geology"]
    ch = ns["fixed_chunks"](t, 64, 0.5)
    assert ch[0][0] == 0 and ch[-1][1] == len(t.rstrip()), "the chunks should start at the first word and end at the last"
    assert all(b[0] < a[1] for a, b in zip(ch, ch[1:])), "with 50% overlap each chunk starts inside the one before"

def check_contains(ns):
    c = ns["contains"]
    assert c((0, 10, 50), [[0, 20, 30]]) and not c((0, 10, 25), [[0, 20, 30]]), "an answer cut in two is not a hit"
    assert not c((1, 10, 50), [[0, 20, 30]]), "the chunk must be in the answer's article"

def check_cut(ns):
    for sid in ["fixed-32-0", "fixed-128-0", "fixed-32-25"]:
        s = S[sid]
        got = ns["cut_answers"](s["size"], s["overlap"])
        assert got == s["cut"], f"{sid}: {s['cut']} questions have no chunk holding a whole answer, got {got}"
