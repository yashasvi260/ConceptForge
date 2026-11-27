# Record REAL training-objective data for Module 05's deep lessons and labs (GPT-2 small, trained and untrained).
# Run with:
#   node scripts/record-m05-training.mjs
# (runs this file in python:3.12-slim with the pinned torch/transformers and the .cache/hf model cache)
import json, math, os, random, statistics, time, urllib.request
from collections import Counter
import torch
import torch.nn.functional as F
import transformers
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

torch.manual_seed(0)
torch.set_num_threads(4)
NAME = "openai-community/gpt2"
tok = GPT2TokenizerFast.from_pretrained(NAME)
model = GPT2LMHeadModel.from_pretrained(NAME, attn_implementation="eager").eval()
cfg = model.config
V = cfg.vocab_size
r = lambda x, n=4: round(float(x), n)
piece = lambda i: tok.decode([int(i)])

book_path = "/root/.cache/huggingface/pg1342.txt"
if not os.path.exists(book_path):
    # Project Gutenberg's own mirror (gutenberg.org itself refuses scripted downloads); public domain.
    req = urllib.request.Request("https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt", headers={"User-Agent": "Mozilla/5.0"})
    open(book_path, "wb").write(urllib.request.urlopen(req).read())
raw = open(book_path, encoding="utf-8").read()
start = raw.index("It is a truth universally acknowledged")
end = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
book = " ".join(raw[start:end].split())          # one space between words: line breaks in the e-book are layout, not text

# ---------------------------------------------------------------- 1. the objective on one real sentence
SENT = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."
ids = tok(SENT, return_tensors="pt")["input_ids"]
with torch.no_grad():
    out = model(ids, labels=ids)
logits = out.logits[0].double()
logp = torch.log_softmax(logits, -1)
toks = ids[0].tolist()
rows = []
for i in range(len(toks) - 1):
    t = toks[i + 1]
    g = int(logits[i].argmax())
    rows.append({
        "input": piece(toks[i]), "target": piece(t), "target_id": t,
        "p_target": r(logp[i, t].exp(), 6), "loss": r(-logp[i, t]),
        "guess": piece(g), "p_guess": r(logp[i, g].exp(), 4), "rank": int((logits[i] > logits[i, t]).sum()) + 1,
    })
manual = -logp[torch.arange(len(toks) - 1), torch.tensor(toks[1:])].mean()
objective = {
    "text": SENT,
    "tokens": [piece(t) for t in toks],
    "ids": toks,
    "rows": rows,
    "hf_loss": r(out.loss, 6),
    "manual_loss": r(manual, 6),
    "chars": len(SENT),
}

# ---------------------------------------------------------------- 2. what a good loss looks like: baselines on 1,024 real tokens
book_ids = tok(book)["input_ids"]
N = cfg.n_positions                                   # 1,024: GPT-2's whole window
evalw = book_ids[:N]
eval_chars = len(tok.decode(evalw))

def lm_loss(m, seq):
    x = torch.tensor([seq])
    with torch.no_grad():
        return float(m(x, labels=x).loss)

trained = lm_loss(model, evalw)
torch.manual_seed(0)
untrained_model = GPT2LMHeadModel(GPT2Config.from_pretrained(NAME)).eval()   # same shape, random weights (HF's init, std 0.02)
untrained = lm_loss(untrained_model, evalw)
rng = random.Random(0)
shuffled_seq = evalw[:]
rng.shuffle(shuffled_seq)
shuffled = lm_loss(model, shuffled_seq)
# Unigram: token counts from the REST of the book (never the 1,024 tokens being scored), add-one smoothing over GPT-2's vocabulary.
counts = Counter(book_ids[N:])
total = sum(counts.values())
uni = -statistics.fmean(math.log((counts[t] + 1) / (total + V)) for t in evalw[1:])
uniform = math.log(V)
baselines = {
    "tokens": N, "chars": eval_chars, "predictions": N - 1,
    "uniform": r(uniform), "untrained": r(untrained), "unigram": r(uni), "shuffled": r(shuffled), "trained": r(trained),
    "unigram_total": total, "unigram_distinct": len(counts),
    "first_tokens": [piece(t) for t in evalw[:12]],
}
# Unigram data for the exercise: each scored token's count in the rest of the book.
unigram_ex = {"total": total, "vocab": V, "target_counts": [counts[t] for t in evalw[1:]]}

# ---------------------------------------------------------------- 3. the gradient at the logits is p - y (checked by autograd)
POS = next(i for i, rw in enumerate(rows) if rw["target"] == " fortune")
z = out.logits[0, POS].detach().double().requires_grad_(True)
y = toks[POS + 1]
loss_one = F.cross_entropy(z[None], torch.tensor([y]))
loss_one.backward()
p = torch.softmax(z.detach(), -1)
by_hand = p.clone()
by_hand[y] -= 1
top = torch.argsort(p, descending=True)[:8].tolist()
show = top if y in top else top[:7] + [y]
grad_at_logits = {
    "position": POS,
    "context": tok.decode(toks[: POS + 1]),
    "target": piece(y),
    "rows": [{"token": piece(i), "p": r(p[i], 6), "y": int(i == y), "autograd": r(z.grad[i], 6), "p_minus_y": r(by_hand[i], 6)} for i in show],
    "max_abs_diff": float(f"{float((z.grad - by_hand).abs().max()):.3g}"),
    "grad_sum": float(f"{float(z.grad.sum()):.3g}"),
    "vocab": V,
}

# ---------------------------------------------------------------- 4. one backward pass: every parameter gets a gradient; backward ≈ 2× forward
train_model = GPT2LMHeadModel.from_pretrained(NAME, attn_implementation="eager")
train_model.train()
for mod in train_model.modules():                     # no dropout, so timings and gradients are repeatable
    if isinstance(mod, torch.nn.Dropout):
        mod.p = 0.0
L = 256
x = torch.tensor([book_ids[N:N + L]])

def fwd():
    return train_model(x, labels=x).loss

fw, bw = [], []
for k in range(6):
    train_model.zero_grad(set_to_none=True)
    t0 = time.perf_counter(); lo = fwd(); t1 = time.perf_counter()
    lo.backward(); t2 = time.perf_counter()
    if k:                                             # first run warms up
        fw.append((t1 - t0) * 1000); bw.append((t2 - t1) * 1000)
params = list(train_model.named_parameters())
n_params = sum(p_.numel() for _, p_ in params)
with_grad = sum(p_.numel() for _, p_ in params if p_.grad is not None)
norms = sorted(((n, float(p_.grad.norm())) for n, p_ in params), key=lambda t: -t[1])
backward = {
    "tokens": L, "cpu_threads": 4,
    "params": n_params, "params_with_grad": with_grad, "tensors": len(params),
    "forward_ms": r(statistics.median(fw), 1), "backward_ms": r(statistics.median(bw), 1),
    "loss": r(lo, 4),
    "global_grad_norm": r(math.sqrt(sum(v * v for _, v in norms)), 4),
    "largest_grad_norms": [{"name": n, "norm": r(v, 4)} for n, v in norms[:5]],
}

print(json.dumps({
    "model": NAME,
    "transformers": transformers.__version__,
    "torch": torch.__version__,
    "config": {"vocab": V, "d_model": cfg.n_embd, "layers": cfg.n_layer, "n_positions": cfg.n_positions},
    "book": "Pride and Prejudice (Project Gutenberg #1342), whitespace normalised",
    "objective": objective,
    "baselines": baselines,
    "unigram": unigram_ex,
    "grad_at_logits": grad_at_logits,
    "backward": backward,
}))
