# The recap's character model in PyTorch: check the hand-written NumPy gradients against autograd, then train it
# with torch.optim.AdamW and the same recipe (warm-up + cosine, clipping, weight decay on the matrices only).
import math, os, urllib.request
import numpy as np
import torch
import torch.nn.functional as F

path = os.path.expanduser("~/.cache/huggingface/pg1342.txt")
if not os.path.exists(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request("https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt", headers={"User-Agent": "Mozilla/5.0"})
    open(path, "wb").write(urllib.request.urlopen(req).read())
raw = open(path, encoding="utf-8").read()
book = " ".join(raw[raw.index("It is a truth universally acknowledged"):raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")].split())
cut = int(0.9 * len(book))
text, val_text = book[:200_000], book[cut:cut + 20_000]     # the same slices as the browser exercise
chars = sorted(set(text + val_text))
stoi = {c: i for i, c in enumerate(chars)}
tr = np.array([stoi[c] for c in text])
va = np.array([stoi[c] for c in val_text])
V, K, D, H = len(chars), 8, 16, 128

def make_batch(ids, batch_size, rng):
    ix = rng.integers(0, len(ids) - K, batch_size)
    return np.stack([ids[i:i + K] for i in ix]), ids[ix + K]

rng = np.random.default_rng(0)
P = {"E": rng.normal(0, 0.1, (V, D)), "W1": rng.normal(0, 1, (K * D, H)) / np.sqrt(K * D), "b1": np.zeros(H),
     "W2": rng.normal(0, 0.1, (H, V)) / np.sqrt(H), "b2": np.zeros(V)}

def numpy_grads(P, X, y):                       # the exercise's hand-written backward pass
    B = len(y)
    e = P["E"][X].reshape(B, -1)
    h = np.tanh(e @ P["W1"] + P["b1"])
    z = h @ P["W2"] + P["b2"]
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    dz = p.copy(); dz[np.arange(B), y] -= 1; dz /= B
    g = {"W2": h.T @ dz, "b2": dz.sum(0)}
    da = (dz @ P["W2"].T) * (1 - h ** 2)
    g["W1"], g["b1"] = e.T @ da, da.sum(0)
    gE = np.zeros_like(P["E"]); np.add.at(gE, X, (da @ P["W1"].T).reshape(B, K, D)); g["E"] = gE
    return g

T = {k: torch.tensor(v, requires_grad=True) for k, v in P.items()}   # float64, like NumPy

def torch_loss(T, X, y):
    e = T["E"][torch.as_tensor(X)].reshape(len(y), -1)
    z = torch.tanh(e @ T["W1"] + T["b1"]) @ T["W2"] + T["b2"]
    return F.cross_entropy(z, torch.as_tensor(y))

X, y = make_batch(tr, 64, np.random.default_rng(1))
torch_loss(T, X, y).backward()
g = numpy_grads(P, X, y)
print("largest |hand-written − autograd| per parameter:")
for k in P:
    print(f"  {k:2s} {np.abs(g[k] - T[k].grad.numpy()).max():.2e}")

# Train with PyTorch's own AdamW; decay only the two matrices, as in the exercise.
for t in T.values():
    t.grad = None
opt = torch.optim.AdamW([{"params": [T["W1"], T["W2"]], "weight_decay": 0.1},
                         {"params": [T["E"], T["b1"], T["b2"]], "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.95), eps=1e-8)
steps, warm = 2000, 100
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s + 1 <= warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s + 1 - warm) / (steps - warm))))
brng = np.random.default_rng(0)
vals = [make_batch(va, 500, np.random.default_rng(100 + i)) for i in range(4)]
for s in range(1, steps + 1):
    X, y = make_batch(tr, 64, brng)
    loss = torch_loss(T, X, y)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(T.values(), 1.0)
    opt.step()
    sched.step()
    if s % 500 == 0:
        with torch.no_grad():
            print(f"step {s}: validation loss {np.mean([float(torch_loss(T, a, b)) for a, b in vals]):.3f}")
