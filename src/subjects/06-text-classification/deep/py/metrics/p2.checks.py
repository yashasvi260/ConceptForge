import numpy as np

def check_two_classes(ns):
    p, r, f = ns["precision_recall_f1"]([[8, 2], [4, 6]])
    assert np.allclose(p, [8 / 12, 6 / 8]), f"precision divides by the column total: expected [0.667, 0.75], got {np.round(p, 3)}"
    assert np.allclose(r, [0.8, 0.6]), f"recall divides by the row total: expected [0.8, 0.6], got {np.round(r, 3)}"
    assert np.allclose(f, [2 * 8 / (12 + 10), 2 * 6 / (8 + 10)]), f"F1 is the harmonic mean, got {np.round(f, 3)}"

def check_never_predicted(ns):
    p, r, f = ns["precision_recall_f1"]([[10, 0], [5, 0]])
    assert np.isfinite(p).all() and np.isfinite(f).all(), "a class that is never predicted must give 0, not nan"
    assert p[1] == 0 and f[1] == 0

def check_averages(ns):
    m, w = ns["macro_and_weighted"]([0.9, 0.1], [90, 10])
    assert abs(m - 0.5) < 1e-9, f"macro treats both classes equally: 0.5, got {m}"
    assert abs(w - 0.82) < 1e-9, f"weighted follows the class sizes: 0.82, got {w}"
