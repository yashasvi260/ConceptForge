# torch.optim.AdamW, checked against the update written by hand, and the difference from Adam + L2 in the loss.
import torch

torch.manual_seed(0)
w0 = torch.randn(5, dtype=torch.float64) * 3
grads = [torch.randn(5, dtype=torch.float64) * 0.01 for _ in range(50)]   # small gradients, big weights
lr, wd = 1e-2, 0.1

def run(opt_name):
    w = w0.clone().requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=wd) if opt_name == "adamw" else torch.optim.Adam([w], lr=lr, weight_decay=wd)
    for g in grads:
        opt.zero_grad(); w.grad = g.clone(); opt.step()
    return w.detach()

w, m, v = w0.clone(), torch.zeros(5, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
for t, g in enumerate(grads, start=1):
    w = w * (1 - lr * wd)                                    # decoupled decay first
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g ** 2
    w = w - lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)

adamw, adam_l2 = run("adamw"), run("adam")                   # torch's Adam(weight_decay=...) adds wd*w to the gradient
print(f"AdamW: max |torch - by hand| = {(adamw - w).abs().max().item():.1e}")
print(f"weight norm: start {w0.norm().item():.3f}, AdamW {adamw.norm().item():.3f}, Adam + L2 {adam_l2.norm().item():.3f}")
