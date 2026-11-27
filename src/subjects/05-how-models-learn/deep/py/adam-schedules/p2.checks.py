import numpy as np

def check_decay_alone(ns):
    w, m, v = ns["adamw_step"](np.array([2.0]), np.array([0.0]), np.zeros(1), np.zeros(1), 1, 0.1, 0.5)
    assert np.allclose(w, [1.9]), f"zero gradient: only the decay acts, 2 − 0.1·0.5·2 = 1.9; got {w}"
    assert np.allclose(m, [0.0]) and np.allclose(v, [0.0]), "the decay must not enter Adam's averages"

def check_matches_torch_formula(ns):
    w, m, v = np.array([1.0, -3.0]), np.zeros(2), np.zeros(2)
    ref_w, ref_m, ref_v = w.copy(), m.copy(), v.copy()
    for t, g in enumerate([np.array([0.5, 0.1]), np.array([-0.2, 0.3])], start=1):
        w, m, v = ns["adamw_step"](w, g, m, v, t, 0.01, 0.1)
        ref_w = ref_w * (1 - 0.01 * 0.1)
        ref_m = 0.9 * ref_m + 0.1 * g; ref_v = 0.999 * ref_v + 0.001 * g ** 2
        ref_w = ref_w - 0.01 * (ref_m / (1 - 0.9 ** t)) / (np.sqrt(ref_v / (1 - 0.999 ** t)) + 1e-8)
    assert np.allclose(w, ref_w, rtol=0, atol=1e-12), f"two steps should give {ref_w}, got {w}"

def check_l2_differs(ns):
    # A big weight with a tiny gradient: AdamW shrinks it by lr·wd·w; with L2, Adam's normalisation caps the shrink at about lr.
    w0 = np.array([10.0])
    a, *_ = ns["adamw_step"](w0, np.array([1e-4]), np.zeros(1), np.zeros(1), 1, 0.01, 1.0)
    b, *_ = ns["adam_l2_step"](w0, np.array([1e-4]), np.zeros(1), np.zeros(1), 1, 0.01, 1.0)
    assert abs((w0 - a)[0] - (0.1 + 0.01)) < 1e-3, f"AdamW: decay 0.01·1·10 = 0.1 plus an Adam step of 0.01, total 0.11; got {(w0 - a)[0]:.4f}"
    assert abs((w0 - b)[0] - 0.01) < 1e-3, f"Adam + L2: the L2 gradient goes through Adam's normalisation, so the step is only lr = 0.01; got {(w0 - b)[0]:.4f}"
