import numpy as np
ravine = np.array([1.0, 20.0])

def check_momentum_rule(ns):
    w, v = ns["momentum_step"](np.array([1.0]), np.array([0.5]), np.array([2.0]), 0.1, 0.9)
    assert np.allclose(v, [2.45]) and np.allclose(w, [0.755]), f"v = 0.9·0.5 + 2 = 2.45, w = 1 − 0.1·2.45 = 0.755; got w={w}, v={v}"

def _steps_to(ns, beta, lr=0.02, tol=1e-6):
    w, v = np.array([4.0, 1.0]), np.zeros(2)
    for k in range(1, 5000):
        w, v = ns["momentum_step"](w, v, ravine * w, lr, beta)
        if np.linalg.norm(w) < tol:
            return k
    return 5000

def check_momentum_helps(ns):
    plain, mom = _steps_to(ns, 0.0), _steps_to(ns, 0.9)
    assert mom < plain / 2, f"on the ravine with lr 0.02, momentum 0.9 should reach 1e-6 at least twice as fast as plain descent ({plain} steps); got {mom}"

def check_clip(ns):
    out, n = ns["clip_by_global_norm"]([np.array([3.0]), np.array([4.0])], 1.0)
    assert abs(n - 5.0) < 1e-12, f"the global norm of [3] and [4] is 5, got {n}"
    assert np.allclose(out[0], [0.6]) and np.allclose(out[1], [0.8]), f"both scaled by 1/5 together: [0.6], [0.8]; got {out}"
    small, n2 = ns["clip_by_global_norm"]([np.array([0.3]), np.array([0.4])], 1.0)
    assert np.allclose(small[0], [0.3]) and abs(n2 - 0.5) < 1e-12, "a norm already under the limit is left unchanged"
