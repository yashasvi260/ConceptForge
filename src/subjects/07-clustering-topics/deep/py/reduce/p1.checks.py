import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]

def check_toy(ns):
    pts = np.array([[0.0], [1], [3]])
    c = ns["contrast"](pts)
    assert abs(c - 7 / 6) < 1e-9, f"points at 0, 1, 3: (3−1)/1, (2−1)/1 and (3−2)/2 average to 1.167, got {c:.4f}"
    r = ns["core_ratio"](pts, k=1)
    assert abs(r - 2 / 3) < 1e-9, f"nearest OTHER point: 1, 1, 2 (mean 1.333); median pair distance 2; ratio 0.667, got {r:.4f}"

def check_uniform(ns):
    lo, hi = (ns["contrast"](np.random.default_rng(1).random((540, d))) for d in (2, 384))
    assert abs(lo - 74.07) < 0.01 and abs(hi - 0.183) < 0.001, f"uniform points: contrast 74.07 in 2-D, 0.183 in 384-D; got {lo:.3f} and {hi:.3f}"
    r = ns["core_ratio"](np.random.default_rng(1).random((540, 384)))
    assert abs(r - 0.941) < 0.001, f"in 384-D uniform data the 10th neighbour is at 0.941 of the median distance, got {r:.3f}"

def check_queries(ns):
    c, r = ns["contrast"](V), ns["core_ratio"](V)
    assert abs(c - 2.416) < 0.001, f"the 540 queries' contrast is 2.416 (like uniform points in about 10-D), got {c:.3f}"
    assert abs(r - 0.607) < 0.001, f"a query's 10th neighbour is at 0.607 of the median distance, got {r:.3f}"
