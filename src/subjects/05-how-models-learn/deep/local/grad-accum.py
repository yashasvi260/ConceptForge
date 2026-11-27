# Gradient accumulation in PyTorch: 4 micro-batches of 8 give the same gradient as one batch of 32,
# as long as each micro-batch's loss is divided by 4. Forgetting the division makes the gradient 4x too big.
import torch
import torch.nn.functional as F

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Embedding(50, 32), torch.nn.Flatten(), torch.nn.Linear(32 * 16, 50))
x = torch.randint(0, 50, (32, 16))
y = torch.randint(0, 50, (32,))

def grads(micro, divide=True):
    model.zero_grad()
    for xs, ys in zip(x.split(32 // micro), y.split(32 // micro)):
        loss = F.cross_entropy(model(xs), ys)
        (loss / micro if divide else loss).backward()       # .backward() ADDS into .grad
    return torch.cat([p.grad.flatten() for p in model.parameters()]).clone()

one = grads(1)
acc = grads(4)
bug = grads(4, divide=False)
print(f"one batch of 32 vs 4 x 8 accumulated: max difference {(one - acc).abs().max().item():.1e}")
print(f"without dividing by 4: gradient norm {bug.norm().item() / one.norm().item():.2f}x too large")
