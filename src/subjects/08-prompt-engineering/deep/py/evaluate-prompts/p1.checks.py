def check_wilson(ns):
    w = ns["wilson"]
    lo, hi = w(353, 400)
    assert abs(lo - 0.847245) < 1e-5 and abs(hi - 0.910478) < 1e-5, f"353 of 400: 84.7% to 91.0%, got {lo:.4f} to {hi:.4f}"
    lo, hi = w(8, 8)
    assert abs(lo - 0.675592) < 1e-5 and abs(hi - 1) < 1e-9, f"8 of 8 right still allows 67.6%: got {lo:.4f} to {hi:.4f}"
    lo, hi = w(0, 10)
    assert abs(lo) < 1e-9 and 0.27 < hi < 0.28, f"0 of 10: from 0 to about 27.8%, got {lo:.4f} to {hi:.4f}"
    assert w(40, 50)[1] - w(40, 50)[0] > 2 * (w(320, 400)[1] - w(320, 400)[0]), "8 times the queries, under half the width"

def check_table(ns):
    g, q = ns["table"]("gemma4:12b"), ns["table"]("qwen2.5-coder:1.5b")
    assert [r[0] for r in g[:3]] == ["shuffle1", "shuffle2", "fewshot"] and g[0][1] == 358, f"gemma's top three: {[r[:2] for r in g[:3]]}"
    assert [r[:2] for r in q[:3]] == [("descriptions", 287), ("message-first", 270), ("guard", 270)], \
        f"qwen's top three, a tie in the order of PROMPTS: {[r[:2] for r in q[:3]]}"
    assert q[-1][:2] == ("bare", 139) and len(q) == 11
    assert all(r[2] < r[1] / 400 < r[3] for r in g + q), "each interval contains its accuracy"
