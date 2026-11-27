# Backprop by hand for a two-layer tanh network, checked against PyTorch's autograd on the same numbers.
import torch
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.randn(4, dtype=torch.float64)
y = torch.tensor(2)
W1 = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
b1 = torch.randn(5, dtype=torch.float64, requires_grad=True)
W2 = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
b2 = torch.randn(3, dtype=torch.float64, requires_grad=True)

h = torch.tanh(x @ W1 + b1)
z = h @ W2 + b2
loss = F.cross_entropy(z[None], y[None])
loss.backward()                                   # autograd

with torch.no_grad():                             # the same gradients by hand
    dz = torch.softmax(z, -1)
    dz[y] -= 1                                    # p - y
    dW2 = torch.outer(h, dz)
    da = (W2 @ dz) * (1 - h ** 2)                 # through W2, then tanh's slope
    dW1 = torch.outer(x, da)
    mine = {"W1": dW1, "b1": da, "W2": dW2, "b2": dz}

print(f"loss: {loss.item():.6f}")
for name, p in {"W1": W1, "b1": b1, "W2": W2, "b2": b2}.items():
    print(f"{name}: shape {tuple(p.shape)}, max |by hand - autograd| = {(mine[name] - p.grad).abs().max().item():.1e}")
