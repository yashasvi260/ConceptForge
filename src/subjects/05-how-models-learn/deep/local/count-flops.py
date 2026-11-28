# Count the real floating-point operations of one GPT-2 small training step (forward + backward) with PyTorch's
# FLOP counter, and compare them with the 6 · N · tokens rule.
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").train()
cfg = model.config
total = sum(p.numel() for p in model.parameters())
wte, wpe = model.transformer.wte.weight.numel(), model.transformer.wpe.weight.numel()
# Looking up an embedding row costs no multiplications, but the output layer reuses the token embedding
# (tied weights) as a 768 × 50,257 matrix multiply. So the parameters that cost FLOPs per token are
# everything except the position table.
N = total - wpe
print(f"parameters: {total:,}; used in matrix multiplies per token: {N:,}")

for T in (128, 1024):
    x = torch.randint(0, cfg.vocab_size, (1, T), generator=torch.Generator().manual_seed(0))
    counter = FlopCounterMode(display=False)
    with counter:
        model(x, labels=x).loss.backward()
    measured = counter.get_total_flops()
    rule = 6 * N * T
    # Attention scores Q·Kᵀ and the weighted sum A·V: 2 · T · T · d multiply-adds each per layer in the
    # forward pass, 3× that with the backward pass. They grow with T², so 6N per token ignores them.
    attn = 3 * 2 * 2 * cfg.n_layer * T * T * cfg.n_embd
    print(f"\n{T} tokens: measured {measured:.4g} FLOPs for forward + backward")
    print(f"  6 · N · T            = {rule:.4g}   measured / rule = {measured / rule:.3f}")
    print(f"  6 · N · T + attention = {rule + attn:.4g}   measured / that = {measured / (rule + attn):.3f}")
    model.zero_grad(set_to_none=True)
