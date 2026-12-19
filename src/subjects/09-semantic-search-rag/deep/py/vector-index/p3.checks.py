F = DATA["index"]["filters"]

def check_post(ns):
    for name, ef in [("article", 10), ("random10", 10), ("random10", 100)]:
        want = F[name][str(ef)]["post"]
        got = ns["summary"](ns["post_filter"], name, ef)
        assert got == want, f"post-filtering, {name}, ef={ef}: expected [returned, of the exact top 10, comparisons] = {want}, got {got}"

def check_walk(ns):
    for name, ef in [("article", 10), ("random10", 10)]:
        want = F[name][str(ef)]["keep"]
        got = ns["summary"](ns["walk_filter"], name, ef)
        assert got == want, f"walking through, {name}, ef={ef}: expected {want}, got {got}"

def check_lesson(ns):
    post = ns["summary"](ns["post_filter"], "random3", 10)
    pre = ns["summary"](ns["pre_filter"], "random3", 10)
    assert post[0] < 500 and pre[0] == 5000, "a 3% filter leaves post-filtering with almost nothing; exact pre-filtering always returns 10"
    assert pre[2] == 5000, "and scores only the 10 allowed paragraphs per question"
