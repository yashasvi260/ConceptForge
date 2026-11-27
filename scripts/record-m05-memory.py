# Record REAL training-memory measurements of GPT-2 small for Module 05's lesson 6. Run with:
#   node scripts/record-m05-memory.mjs
# Weights, gradients and AdamW state are counted from the real tensors. Activations are the tensors autograd keeps for
# the backward pass, counted with saved_tensors_hooks (unique storages, parameters excluded), batch 1.
import json, statistics, time
import torch
import transformers
from transformers import GPT2LMHeadModel

torch.manual_seed(0)
torch.set_num_threads(4)
NAME = "openai-community/gpt2"
MB = 1024 ** 2
r = lambda x, n=1: round(float(x), n)

def load(attn="eager"):
    m = GPT2LMHeadModel.from_pretrained(NAME, attn_implementation=attn)
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    return m

def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)

# ---------------------------------------------------------------- weights, gradients, optimiser state
model = load()
params = list(model.parameters())
n_params = sum(p.numel() for p in params)
ids = torch.randint(0, model.config.vocab_size, (1, 128), generator=torch.Generator().manual_seed(0))
model(ids, labels=ids).loss.backward()
opt = torch.optim.AdamW(params, lr=1e-4)
opt.step()
state = [v for st in opt.state.values() for k, v in st.items() if torch.is_tensor(v) and k != "step"]
static = {
    "params": n_params,
    "weights_mb": r(nbytes(params) / MB),
    "grads_mb": r(nbytes([p.grad for p in params]) / MB),
    "adam_mb": r(nbytes(state) / MB),
    "adam_tensors": len(state),
    "dtype": str(params[0].dtype),
}

# ---------------------------------------------------------------- activations saved for backward
def saved_activation_mb(m, T, autocast=False):
    pstores = {p.untyped_storage().data_ptr() for p in m.parameters()}
    pshapes = {tuple(p.shape) for p in m.parameters()} | {tuple(p.shape[::-1]) for p in m.parameters()}
    seen, copies = {}, {}

    def pack(t):
        st = t.untyped_storage()
        ptr = st.data_ptr()
        if ptr in pstores:
            return t
        # Under autocast, 16-bit copies of the weights are saved too; count them apart from activations.
        if autocast and t.dtype == torch.bfloat16 and tuple(t.shape) in pshapes and T not in t.shape:
            copies[ptr] = st.nbytes()
        else:
            seen[ptr] = st.nbytes()
        return t

    x = torch.randint(0, m.config.vocab_size, (1, T), generator=torch.Generator().manual_seed(1))
    m.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        if autocast:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = m(x, labels=x).loss
        else:
            loss = m(x, labels=x).loss
    mb = sum(seen.values()) / MB
    loss.backward()
    return (mb, sum(copies.values()) / MB) if autocast else mb

def step_ms(m, T, reps=3):
    x = torch.randint(0, m.config.vocab_size, (1, T), generator=torch.Generator().manual_seed(2))
    out = []
    for k in range(reps + 1):
        m.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        m(x, labels=x).loss.backward()
        if k:
            out.append((time.perf_counter() - t0) * 1000)
    return statistics.median(out)

LENGTHS = [128, 256, 512, 1024]
plain = load()
ckpt = load()
ckpt.gradient_checkpointing_enable()
ckpt.config.use_cache = False
sdpa = load("sdpa")
acts = []
for T in LENGTHS:
    acts.append({
        "tokens": T,
        "eager_mb": r(saved_activation_mb(plain, T)),
        "checkpointing_mb": r(saved_activation_mb(ckpt, T)),
        **dict(zip(["bf16_autocast_mb", "bf16_weight_copies_mb"], map(r, saved_activation_mb(plain, T, autocast=True)))),
        "sdpa_mb": r(saved_activation_mb(sdpa, T)),
    })
timing = {"tokens": 512, "plain_ms": r(step_ms(plain, 512)), "checkpointing_ms": r(step_ms(ckpt, 512)), "cpu_threads": 4}

cfg = model.config
print(json.dumps({
    "model": NAME,
    "transformers": transformers.__version__,
    "torch": torch.__version__,
    "config": {"layers": cfg.n_layer, "d_model": cfg.n_embd, "heads": cfg.n_head, "vocab": cfg.vocab_size},
    "static": static,
    "activations": acts,
    "timing": timing,
}))
