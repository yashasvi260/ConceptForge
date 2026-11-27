import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(512, 3)); y = X @ np.array([2.0, -1.0, 0.5]) + 0.1 * rng.normal(size=512)
best = np.linalg.lstsq(X, y, rcond=None)[0]
best_loss = float(np.mean((X @ best - y) ** 2))

def check_converges(ns):
    w, losses = ns["sgd"](X, y, 0.05, 32, 5, np.random.default_rng(1))
    assert len(losses) == 5, f"one full-data loss per epoch: 5, got {len(losses)}"
    assert np.allclose(w, best, atol=0.02), f"5 epochs of mini-batch SGD should land near the exact least-squares answer {np.round(best, 3)}, got {np.round(w, 3)}"
    assert losses[-1] < 1.05 * best_loss, f"final loss {losses[-1]:.4f} should be within 5% of the best possible {best_loss:.4f}"

def check_steps_per_epoch(ns):
    # One epoch with lr = 0 except the count: with batch 512 there is exactly one step, so 1 epoch moves w once.
    w1, _ = ns["sgd"](X, y, 0.05, 512, 1, np.random.default_rng(1))
    one = 0.05 * 2 * X.T @ y / len(X)
    assert np.allclose(w1, one), "batch = all 512 rows gives one full-batch step per epoch"
    w2, _ = ns["sgd"](X, y, 0.05, 32, 1, np.random.default_rng(1))
    assert np.linalg.norm(w2 - best) < np.linalg.norm(w1 - best), "batches of 32 take 16 steps per epoch, so one epoch gets much closer than one full-batch step"
