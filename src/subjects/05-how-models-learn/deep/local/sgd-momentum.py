# PyTorch's SGD with momentum, checked against the update written by hand (v = beta*v + g; w = w - lr*v),
# and compared with the "averaged" textbook form v = beta*v + (1 - beta)*g, which takes 10x smaller steps at beta 0.9.
import torch

curv = torch.tensor([1.0, 20.0], dtype=torch.float64)      # the ravine from the lesson: L = 1/2 (w1^2 + 20 w2^2)
loss_fn = lambda w: 0.5 * (curv * w ** 2).sum()

w = torch.tensor([4.0, 1.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.02, momentum=0.9)
hand, v = torch.tensor([4.0, 1.0], dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
avg, va = hand.clone(), torch.zeros(2, dtype=torch.float64)

for step in range(1, 101):
    opt.zero_grad()
    loss_fn(w).backward()
    opt.step()
    v = 0.9 * v + curv * hand                               # PyTorch's convention
    hand = hand - 0.02 * v
    va = 0.9 * va + 0.1 * (curv * avg)                       # the averaged form
    avg = avg - 0.02 * va
    if step in (1, 10, 100):
        print(f"step {step:3d}: torch loss {loss_fn(w).item():.3e} | by hand {loss_fn(hand).item():.3e} | averaged form {loss_fn(avg).item():.3e}")
print(f"max |torch - by hand| = {(w.detach() - hand).abs().max().item():.1e}")
