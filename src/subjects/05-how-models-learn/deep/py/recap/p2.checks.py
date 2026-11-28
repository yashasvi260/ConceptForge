import numpy as np

def small_problem():
    rng = np.random.default_rng(5)
    P = {"E": rng.normal(0, 1, (6, 3)), "W1": rng.normal(0, 1, (12, 5)), "b1": rng.normal(0, 1, 5),
         "W2": rng.normal(0, 1, (5, 6)), "b2": rng.normal(0, 1, 6)}
    X = np.array([[0, 1, 2, 0], [3, 3, 4, 5], [5, 0, 1, 1]])   # repeated characters exercise np.add.at
    return P, X, np.array([2, 0, 5])

def check_loss_at_start(ns):
    loss, _ = ns["forward_backward"](ns["P"], ns["X"], ns["y"])
    assert abs(loss - np.log(82)) < 0.05, f"with tiny output weights every character is about equally likely, so the loss starts near ln 82 = 4.407; got {loss:.4f}"

def check_against_numeric(ns):
    P, X, y = small_problem()
    _, g = ns["forward_backward"](P, X, y)
    for name in ("E", "W1", "b1", "W2", "b2"):
        for idx in list(np.ndindex(P[name].shape))[:12]:
            old = P[name][idx]
            P[name][idx] = old + 1e-6; up = ns["forward_backward"](P, X, y)[0]
            P[name][idx] = old - 1e-6; down = ns["forward_backward"](P, X, y)[0]
            P[name][idx] = old
            num = (up - down) / 2e-6
            assert abs(g[name][idx] - num) < 1e-6, f"gradient of {name}{list(idx)}: numeric {num:.6f}, yours {g[name][idx]:.6f}"
