# Record a REAL compute-optimal scaling sweep for Module 05's lesson 7: IsoFLOP profiles (Hoffmann et al. 2022,
# "Approach 2") for tiny character-level GPTs on twelve public-domain novels from Project Gutenberg (about 10M characters,
# so even the longest run sees each character fewer than 3 times).
# Run with:
#   node scripts/record-m05-scaling.mjs
# (python:3.12-slim, pinned torch, CPU). For each fixed compute budget C, several model sizes N are trained on
# D = C / (6N) characters, each with its own warm-up + cosine schedule ending exactly at D, and the final
# validation loss is recorded. Same data order, same seeds, same recipe; only N and D change.
import json, math, os, sys, time, unicodedata
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

# Austen's six novels, then Brontë, Dickens and Eliot. Each is downloaded once by the .mjs wrapper into .cache/hf.
BOOKS = [1342, 158, 161, 105, 121, 141, 1260, 768, 1400, 98, 145, 766]
QUOTES = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2014": "--", "\u2013": "-", "\u2026": "..."}

def body(book_id):
    raw = open(f"/root/.cache/huggingface/pg{book_id}.txt", encoding="utf-8-sig").read()
    title = next((l[7:].strip() for l in raw.splitlines() if l.startswith("Title: ")), str(book_id))
    a = raw.index("*** START OF THE PROJECT GUTENBERG EBOOK")
    a = raw.index("\n", a) + 1
    b = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
    text = "".join(QUOTES.get(c, c) for c in raw[a:b])
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()   # plain ASCII: accents dropped
    return title, " ".join(text.split())

books = [body(b) for b in BOOKS]
train_txt, val_txt, book_info = [], [], []
for (title, text), bid in zip(books, BOOKS):
    cut = int(0.95 * len(text))                       # the last 5% of every book is held out for validation
    train_txt.append(text[:cut])
    val_txt.append(text[cut:])
    book_info.append({"id": bid, "title": title, "chars": len(text)})
train_s, val_s = " ".join(train_txt), " ".join(val_txt)
chars = sorted(set(train_s) | set(val_s))
stoi = {c: i for i, c in enumerate(chars)}
train_data = torch.tensor([stoi[c] for c in train_s], dtype=torch.long)
val_data = torch.tensor([stoi[c] for c in val_s], dtype=torch.long)
V = len(chars)
CTX, BATCH = 64, 32
TOK_PER_STEP = CTX * BATCH

# (layers, d_model, heads): from about 3 thousand to about 5 million parameters
SIZES = [(1, 8, 2), (1, 16, 2), (1, 32, 4), (2, 48, 4), (2, 64, 4), (3, 96, 4), (4, 128, 4), (4, 192, 6), (6, 256, 8)]
BUDGETS = [3e11, 1e12, 3e12, 1e13, 3e13]
MIN_STEPS, MAX_STEPS = 100, 22000
ONLY = [float(a) for a in sys.argv[1:]]            # optional: record only these budgets (quick tests)

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.d, self.h = d, h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(self.d, -1)
        q, k, v = (t.view(B, T, self.h, self.d // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, self.d))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))

class TinyGPT(nn.Module):
    def __init__(self, layers, d, h):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

def batch_from(src, g):
    ix = torch.randint(len(src) - CTX - 1, (BATCH,), generator=g)
    return torch.stack([src[i:i + CTX] for i in ix]), torch.stack([src[i + 1:i + CTX + 1] for i in ix])

def loss_of(m, x, y):
    return F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))

VAL = [batch_from(val_data, torch.Generator().manual_seed(1234)) for _ in range(32)]
TR = [batch_from(train_data, torch.Generator().manual_seed(4321)) for _ in range(32)]

@torch.no_grad()
def evaluate(m, batches):
    m.eval()
    out = sum(float(loss_of(m, x, y)) for x, y in batches) / len(batches)
    m.train()
    return out

def n_params(cfg):
    return sum(p.numel() for p in TinyGPT(*cfg).parameters())

def peak_lr(d):
    return 3e-3 * math.sqrt(64 / d)                 # wider models get a smaller learning rate

def train(cfg, steps):
    torch.manual_seed(0)
    m = TinyGPT(*cfg)
    o = torch.optim.AdamW(m.parameters(), lr=peak_lr(cfg[1]), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    warm = max(10, steps // 20)
    g = torch.Generator().manual_seed(7)
    curve, every = [], max(1, steps // 10)
    t0 = time.perf_counter()
    for s in range(steps):
        lr = peak_lr(cfg[1]) * ((s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
        for pg in o.param_groups:
            pg["lr"] = lr
        x, y = batch_from(train_data, g)
        loss = loss_of(m, x, y)
        o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
        if (s + 1) % every == 0 and s + 1 < steps:
            curve.append({"step": s + 1, "val": round(evaluate(m, VAL[:8]), 4)})
    secs = time.perf_counter() - t0
    return round(evaluate(m, VAL), 4), round(evaluate(m, TR), 4), curve, round(secs, 1)

sizes = [{"layers": l, "d_model": d, "heads": h, "params": n_params((l, d, h)), "peak_lr": round(peak_lr(d), 6)} for l, d, h in SIZES]
runs = []
for C in (ONLY or BUDGETS):
    for i, (cfg, sz) in enumerate(zip(SIZES, sizes)):
        steps = round(C / (6 * sz["params"] * TOK_PER_STEP))
        if not MIN_STEPS <= steps <= MAX_STEPS:
            continue
        val, tr, curve, secs = train(cfg, steps)
        D = steps * TOK_PER_STEP
        runs.append({"budget": C, "size": i, "params": sz["params"], "steps": steps, "tokens": D,
                     "flops": 6 * sz["params"] * D, "epochs": round(D / len(train_data), 2),
                     "val": val, "train": tr, "curve": curve, "seconds": secs})
        print(f"C={C:.0e} N={sz['params']:>8,} steps={steps:>5} val={val:.4f} {secs:.0f}s", file=sys.stderr, flush=True)

print(json.dumps({
    "torch": torch.__version__,
    "data": {"text": "12 Project Gutenberg novels, plain ASCII characters", "books": book_info, "train_chars": len(train_data),
             "val_chars": len(val_data), "vocab": V, "held_out": "last 5% of every book"},
    "recipe": {"context": CTX, "batch": BATCH, "tokens_per_step": TOK_PER_STEP, "optimizer": "AdamW betas (0.9, 0.95), weight decay 0.1, clip 1.0",
               "schedule": "warm-up 5% (at least 10 steps), cosine to 10% of peak at the run's last step",
               "peak_lr": "3e-3 * sqrt(64 / d_model)", "flops": "6 * params * tokens (all parameters, attention FLOPs not counted)",
               "steps_range": [MIN_STEPS, MAX_STEPS]},
    "sizes": sizes,
    "runs": runs,
}))
