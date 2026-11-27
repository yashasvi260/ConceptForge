# What training GPT-2 small holds in memory: weights, gradients and AdamW state counted from the real tensors, and the
# activations autograd saves for the backward pass at 512 tokens, with and without gradient checkpointing.
import torch
from transformers import GPT2LMHeadModel

MB = 1024 ** 2
size = lambda ts: sum(t.numel() * t.element_size() for t in ts) / MB

def saved_mb(model, tokens):
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = {}
    def pack(t):
        if t.untyped_storage().data_ptr() not in params:
            seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t
    x = torch.randint(0, 50257, (1, tokens), generator=torch.Generator().manual_seed(0))
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = model(x, labels=x).loss
    loss.backward()
    return sum(seen.values()) / MB

# Dropout off (GPT-2 defaults to 0.1): with it on, its random masks are saved for the backward pass as well.
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager", resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0).train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
print(f"activations saved at 512 tokens:      {saved_mb(model, 512):7.1f} MB")
opt.step()
state = [v for s in opt.state.values() for k, v in s.items() if k != "step"]
print(f"weights:   {size(model.parameters()):7.1f} MB")
print(f"gradients: {size(p.grad for p in model.parameters()):7.1f} MB")
print(f"AdamW m+v: {size(state):7.1f} MB")
model.gradient_checkpointing_enable()
model.zero_grad(set_to_none=True)
print(f"with gradient checkpointing, at 512:  {saved_mb(model, 512):7.1f} MB")
