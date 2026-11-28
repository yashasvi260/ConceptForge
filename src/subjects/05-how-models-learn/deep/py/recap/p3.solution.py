import numpy as np

def lr_at(t, steps, peak, warmup):
    """Linear warm-up to peak, then cosine decay to 10% of peak at the last step (step 4)."""
    if t <= warmup:
        return peak * t / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - warmup) / (steps - warmup))))

def train(P, tr, va, steps=2000, batch_size=64, peak=3e-3, warmup=100, wd=0.1, clip=1.0, seed=0):
    """AdamW (betas 0.9, 0.95) with warm-up + cosine, global-norm clipping, and weight decay on W1 and W2 only.
    Returns {"train": [loss per step], "val": [(step, validation loss) every 250 steps]}."""
    rng = np.random.default_rng(seed)
    vb = [make_batch(va, K, 500, np.random.default_rng(100 + i)) for i in range(4)]
    evaluate = lambda: float(np.mean([forward_backward(P, X, y)[0] for X, y in vb]))
    m, v = ({k: np.zeros_like(x) for k, x in P.items()} for _ in range(2))
    hist = {"train": [], "val": [(0, evaluate())]}
    for t in range(1, steps + 1):
        loss, g = forward_backward(P, *make_batch(tr, K, batch_size, rng))
        scale = min(1.0, clip / (np.sqrt(sum(float((x ** 2).sum()) for x in g.values())) + 1e-6))
        lr = lr_at(t, steps, peak, warmup)
        for k in P:
            gk = g[k] * scale                                   # clip by the global norm (step 3)
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.95 * v[k] + 0.05 * gk ** 2
            step = (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.95 ** t)) + 1e-8)
            P[k] -= lr * (step + wd * P[k] if k in ("W1", "W2") else step)   # AdamW: decay outside the averages
        hist["train"].append(loss)
        if t % 250 == 0:
            hist["val"].append((t, evaluate()))
    return hist

P = init_params(len(chars), K, 16, 128, np.random.default_rng(0))
hist = train(P, tr, va)
print("validation loss:", [(s, round(l, 3)) for s, l in hist["val"]])
