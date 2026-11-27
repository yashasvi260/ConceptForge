# Record REAL training runs of a tiny character-level GPT on Pride and Prejudice for Module 05's lessons 3–5.
# Run with:
#   node scripts/record-m05-runs.mjs
# (python:3.12-slim, pinned torch, CPU). Every run uses the same initial weights and the same batches (seeded),
# so curves differ only by the setting being compared.
import json, math, os, sys, time, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
ONLY = set(sys.argv[1:])              # optional: names of run groups to record (for quick tests)

book_path = "/root/.cache/huggingface/pg1342.txt"
if not os.path.exists(book_path):
    req = urllib.request.Request("https://gutenberg.pglaf.org/cache/epub/1342/pg1342.txt", headers={"User-Agent": "Mozilla/5.0"})
    open(book_path, "wb").write(urllib.request.urlopen(req).read())
raw = open(book_path, encoding="utf-8").read()
start = raw.index("It is a truth universally acknowledged")
end = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
book = " ".join(raw[start:end].split())
chars = sorted(set(book))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in book], dtype=torch.long)
n_train = int(0.9 * len(data))
train_data, val_data = data[:n_train], data[n_train:]
V = len(chars)

CTX, D, LAYERS, HEADS, BATCH, STEPS = 64, 64, 2, 4, 32, 1500
DROPOUT = 0.0                         # set per run (lesson 5); 0 everywhere else
EVAL_EVERY, EVAL_BATCHES, LOG_EVERY = 100, 16, 25

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.fc, self.out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, x):
        p = DROPOUT if self.training else 0.0
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, -1)
        q, k, v = (t.view(B, T, HEADS, D // HEADS).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(B, T, D)), p)
        return x + F.dropout(self.out(F.gelu(self.fc(self.ln2(x)))), p)

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, D), nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, V)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

def batch_from(src, g, b=BATCH):
    ix = torch.randint(len(src) - CTX - 1, (b,), generator=g)
    x = torch.stack([src[i:i + CTX] for i in ix])
    y = torch.stack([src[i + 1:i + CTX + 1] for i in ix])
    return x, y

def loss_of(m, x, y):
    return F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))

g_val = torch.Generator().manual_seed(1234)
VAL = [batch_from(val_data, g_val) for _ in range(EVAL_BATCHES)]
g_tr = torch.Generator().manual_seed(4321)
TRAIN_EVAL = [batch_from(train_data, g_tr) for _ in range(EVAL_BATCHES)]

@torch.no_grad()
def evaluate(m, batches):
    m.eval()
    out = sum(float(loss_of(m, x, y)) for x, y in batches) / len(batches)
    m.train()
    return out

torch.manual_seed(0)
INIT = TinyGPT().state_dict()
N_PARAMS = sum(p.numel() for p in TinyGPT().parameters())
r = lambda x, n=4: (round(float(x), n) if math.isfinite(float(x)) else None)

def lr_at(step, peak, warmup, decay, final_frac=0.1):
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    if not decay:
        return peak
    t = (step - warmup) / max(1, STEPS - warmup)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))

def run(name, opt="sgd", lr=0.1, momentum=0.0, wd=0.0, l2=0.0, warmup=0, decay=False, clip=None, steps=STEPS,
        train_src=None, track=None, batch=BATCH, eval_every=EVAL_EVERY, dropout=0.0):
    global DROPOUT
    DROPOUT = dropout
    torch.manual_seed(11)                          # dropout masks repeat across runs
    m = TinyGPT()
    m.load_state_dict(INIT)
    m.train()
    if opt == "sgd":
        o = torch.optim.SGD(m.parameters(), lr=lr, momentum=momentum)
    elif opt == "adam":
        o = torch.optim.Adam(m.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    else:
        o = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    g = torch.Generator().manual_seed(7)           # the same batches, in the same order, for every run
    src = train_data if train_src is None else train_src
    # Training loss is measured on the data the run trains on (a slice of the book for the overfitting runs).
    tr_eval = TRAIN_EVAL if train_src is None else [batch_from(src, torch.Generator().manual_seed(4321)) for _ in range(EVAL_BATCHES)]
    log, val, block, norms, wnorm, streams, first = [], [], [], [], [], {}, []
    diverged_at = None
    t0 = time.perf_counter()
    for step in range(steps):
        cur = lr_at(step, lr, warmup, decay)
        for pg in o.param_groups:
            pg["lr"] = cur
        x, y = batch_from(src, g, batch)
        loss = loss_of(m, x, y)
        if l2:
            loss_for_grad = loss + 0.5 * l2 * sum((p ** 2).sum() for p in m.parameters())
        else:
            loss_for_grad = loss
        o.zero_grad(set_to_none=True)
        loss_for_grad.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), clip if clip else float("inf")))
        if track:
            for key, (pname, idx) in track.items():
                p = dict(m.named_parameters())[pname]
                streams.setdefault(key, []).append(r(p.grad.reshape(-1)[idx], 6))
        o.step()
        lv = float(loss)
        block.append(lv)
        if step < 50:
            first.append({"step": step + 1, "loss": r(lv) if lv < 1e6 else None, "grad_norm": r(gn, 3) if math.isfinite(gn) and gn < 1e9 else None})
        norms.append(gn)
        if not math.isfinite(lv) or lv > 50:
            diverged_at = step
            log.append({"step": step + 1, "loss": None, "grad_norm": None, "lr": r(cur, 6)})
            break
        if (step + 1) % LOG_EVERY == 0:
            log.append({"step": step + 1, "loss": r(sum(block) / len(block)), "grad_norm": r(max(norms), 3), "lr": r(cur, 6)})
            block, norms = [], []
        if (step + 1) % eval_every == 0 or step == 0:
            val.append({"step": step + 1, "train": r(evaluate(m, tr_eval)), "val": r(evaluate(m, VAL))})
            wnorm.append({"step": step + 1, "norm": r(math.sqrt(sum(float((p ** 2).sum()) for p in m.parameters())), 3)})
    out = {
        "name": name, "opt": opt, "lr": lr, "batch": batch, "dropout": dropout,
        "train_chars": int(len(src)), "epochs": r(steps * batch * CTX / len(src), 2), "momentum": momentum, "weight_decay": wd, "l2": l2, "warmup": warmup,
        "cosine": decay, "clip": clip, "steps": steps, "first": first, "log": log, "eval": val, "weight_norm": wnorm,
        "diverged_at": diverged_at, "seconds": r(time.perf_counter() - t0, 1),
        "final_val": val[-1]["val"] if val and diverged_at is None else None,
    }
    if streams:
        out["streams"] = streams
    return out, m

@torch.no_grad()
def sample(m, prompt, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([[stoi[c] for c in prompt]])
    m.eval()
    for _ in range(n):
        p = torch.softmax(m(idx[:, -CTX:])[0, -1], -1)
        idx = torch.cat([idx, torch.multinomial(p, 1, generator=g)[None]], 1)
    m.train()
    return "".join(chars[i] for i in idx[0].tolist())

groups = {}
want = lambda k: not ONLY or k in ONLY

# Lesson 3: plain SGD at six learning rates; momentum; clipping on the largest.
if want("sgd_lr"):
    groups["sgd_lr"] = [run(f"SGD lr {lr}", "sgd", lr)[0] for lr in [0.01, 0.1, 0.3, 1.0, 3.0, 10.0]]
if want("momentum"):
    groups["momentum"] = [run(f"SGD lr {lr}, momentum 0.9", "sgd", lr, momentum=0.9)[0] for lr in [0.03, 0.1, 0.3]]
if want("clip"):
    groups["clip"] = [run("SGD lr 10, clip 1.0", "sgd", 10.0, clip=1.0)[0]]

# Lesson 3: how noisy is a mini-batch gradient? Cosine with a 2,048-sequence gradient, at init and after 500 Adam steps.
def flat_grad(m, xs, ys):
    m.zero_grad(set_to_none=True)
    loss_of(m, xs, ys).backward()
    return torch.cat([p.grad.reshape(-1) for p in m.parameters()]).clone()

def noise_at(m, label):
    g = torch.Generator().manual_seed(99)
    big = [batch_from(train_data, g, 256) for _ in range(8)]
    ref = sum(flat_grad(m, x, y) for x, y in big) / len(big)
    rows = []
    for b in [1, 4, 16, 64, 256]:
        cos, rel = [], []
        for _ in range(20):
            x, y = batch_from(train_data, g, b)
            gr = flat_grad(m, x, y)
            cos.append(float(F.cosine_similarity(gr, ref, 0)))
            rel.append(float((gr - ref).norm() / ref.norm()))
        rows.append({"batch": b, "cosine": r(sum(cos) / len(cos)), "rel_error": r(sum(rel) / len(rel))})
    return {"when": label, "rows": rows}

if want("noise"):
    m0 = TinyGPT(); m0.load_state_dict(INIT)
    _, m500 = run("Adam lr 0.003 (500 steps)", "adam", 3e-3, steps=500)
    groups["noise"] = [noise_at(m0, "at initialisation"), noise_at(m500, "after 500 Adam steps")]

# Lesson 4: optimisers at their best learning rate from a small sweep; Adam gradient streams for 3 weights.
TRACK = {
    "token embedding of 'z'": ("tok.weight", stoi["z"] * D + 0),
    "token embedding of 'e'": ("tok.weight", stoi["e"] * D + 0),
    "output bias of 'e'": ("head.bias", stoi["e"]),
}
if want("optim"):
    adam_runs = [run(f"Adam lr {lr}", "adam", lr)[0] for lr in [3e-4, 1e-3, 3e-3, 1e-2]]
    stream_run, _ = run("Adam lr 0.003, tracked", "adam", 3e-3, steps=200, track=TRACK)
    groups["optim"] = adam_runs
    groups["streams"] = stream_run["streams"]

# Lesson 4: weight decay. AdamW decoupled vs Adam with an L2 term in the loss.
if want("decay"):
    groups["decay"] = [run(f"AdamW wd {wd}", "adamw", 3e-3, wd=wd)[0] for wd in [0.0, 0.1, 1.0]] + \
                      [run("Adam + L2 1e-3 in the loss", "adam", 3e-3, l2=1e-3)[0]]

# Lesson 4: warm-up and cosine decay at a high and a normal learning rate.
if want("schedule"):
    sched = []
    for lr in [3e-3, 3e-2]:
        for warmup, decay in [(0, False), (100, False), (100, True)]:
            label = f"Adam lr {lr}" + (", warm-up 100" if warmup else "") + (", cosine to 10%" if decay else "")
            res, mm = run(label, "adam", lr, warmup=warmup, decay=decay)
            sched.append(res)
    groups["schedule"] = sched

# Samples from the best Adam run at three points of training (for the recap).
if want("samples"):
    snaps = {}
    for steps in [1, 300, STEPS]:
        _, mm = run(f"Adam lr 0.003, {steps} steps", "adam", 3e-3, steps=steps, warmup=100, decay=steps == STEPS)
        snaps[str(steps)] = sample(mm, "It is a truth", 160)
    groups["samples"] = snaps

# Lesson 5: the same number of tokens (1,500 × 32 sequences) at three batch sizes; Adam lr 0.003.
if want("batch"):
    groups["batch"] = [run(f"batch {b}", "adam", 3e-3, batch=b, steps=1500 * 32 // b, eval_every=100 * 32 // b)[0] for b in [8, 32, 128]]

# Lesson 5: gradient accumulation. One batch of 32 vs the same 32 sequences as 4 micro-batches of 8, loss / 4 each.
if want("accum"):
    torch.set_default_dtype(torch.float64)        # float64 so the only difference left is the order of additions
    INIT64 = {k: v.double() for k, v in INIT.items()}
    def accum64(micro):
        m = TinyGPT().double(); m.load_state_dict(INIT64); m.train()
        o = torch.optim.Adam(m.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(7)
        losses = []
        for step in range(200):
            x, y = batch_from(train_data, g, 32)
            o.zero_grad(set_to_none=True)
            total = 0.0
            for xs, ys in zip(x.split(32 // micro), y.split(32 // micro)):
                loss = loss_of(m, xs, ys) / micro
                loss.backward()
                total += float(loss)
            o.step()
            losses.append(total)
        return m, losses
    m1, l1 = accum64(1)
    m4, l4 = accum64(4)
    torch.set_default_dtype(torch.float32)
    diff = max(float((a - b).abs().max()) for a, b in zip(m1.parameters(), m4.parameters()))
    groups["accum"] = {
        "steps": 200, "batch": 32, "micro": 8, "accum_steps": 4,
        "loss_one_batch": [r(v, 6) for v in l1[::10]], "loss_accumulated": [r(v, 6) for v in l4[::10]],
        "max_loss_diff": float(f"{max(abs(a - b) for a, b in zip(l1, l4)):.3g}"),
        "max_weight_diff": float(f"{diff:.3g}"),
    }

# Lesson 5: overfitting. Small slices of the book, many epochs; then dropout and weight decay on the smallest slice.
if want("overfit"):
    over = []
    for n in [20_000, 80_000]:
        over.append(run(f"{n:,} characters", "adam", 3e-3, steps=3000, train_src=train_data[:n])[0])
    over.append(run("20,000 characters, dropout 0.2", "adam", 3e-3, steps=3000, train_src=train_data[:20_000], dropout=0.2)[0])
    over.append(run("20,000 characters, AdamW wd 0.1", "adamw", 3e-3, wd=0.1, steps=3000, train_src=train_data[:20_000])[0])
    over.append(run("whole training set", "adam", 3e-3, steps=3000)[0])
    groups["overfit"] = over

print(json.dumps({
    "torch": torch.__version__,
    "book": "Pride and Prejudice (Project Gutenberg #1342), whitespace normalised",
    "chars": len(book), "vocab": V, "vocab_chars": "".join(chars),
    "train_chars": int(n_train), "val_chars": int(len(data) - n_train),
    "model": {"layers": LAYERS, "d_model": D, "heads": HEADS, "context": CTX, "params": N_PARAMS},
    "batch": BATCH, "steps": STEPS, "eval_every": EVAL_EVERY, "eval_batches": EVAL_BATCHES, "log_every": LOG_EVERY,
    "uniform_loss": r(math.log(V)),
    "groups": groups,
}))
