# Worked example for "evaluate-prompts": the eleven prompts recorded on Module 06's 400 BANKING77 test queries (lesson 2's
# nine variants and Module 06's letters and few-shot prompts, Ollama, temperature 0), compared with intervals and paired
# tests. No model was run for this lesson.
import json
import math
import re
import numpy as np
D = DATA["m08"]
I, M = D["instructions"], D["m06"]
L = M["labels"]
Y = [L[t] for t in M["test"]["y"]]
N = len(Y)
G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"
PROMPTS = ["bare", "names", "descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3", "message-first", "guard", "letters", "fewshot"]
Z = 1.959964   # the 97.5th percentile of the normal distribution

def half_up(x, d):
    """Round half up, as the labs' JavaScript does (Python's own rounding is half-even)."""
    return math.floor(x * 10 ** d + 0.5) / 10 ** d
def pct(x):
    return f"{half_up(100 * x, 1):.1f}%"
def pts(x):
    """Percentage points with a sign."""
    v = half_up(100 * x, 1)
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}"
def pval(p):
    return "< 0.001" if p < 0.001 else f"{half_up(p, 3):.3f}"

# Reading the answers: lesson 2's parser for named categories (none counts as an answer for the guard prompt), Module 06's
# letters for the letters and few-shot prompts
def parse_label(answer, allow_none=False):
    text, found = answer.lower(), []
    for label in L + (["none"] if allow_none else []):
        m = re.search(r"(?<![a-z_])" + label.replace("_", "[_ ]") + r"(?![a-z_])", text)
        if m:
            found.append((m.start(), label))
    return min(found)[1] if found else None
def letter(out):
    s = re.sub(r"[.\s]+$", "", out)
    return L["ABCDEFGHIJ".index(s)] if s and s in "ABCDEFGHIJ" else None
def correct(model, prompt):
    """1 for each query answered right, else 0."""
    if prompt in ("letters", "fewshot"):
        pred = [letter(o) for o in M["runs"][model][prompt]["out"]]
    else:
        pred = [parse_label(o, prompt == "guard") for o in I["runs"][model][prompt + "/test"]["out"]]
    return np.array([p == y for p, y in zip(pred, Y)], dtype=int)
C = {m: np.array([correct(m, p) for p in PROMPTS]) for m in (G, Q)}

# 1. Accuracy with a 95% Wilson interval
def wilson(k, n):
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return centre - half, centre + half
ranks = []
for m in (G, Q):
    for i in sorted(range(len(PROMPTS)), key=lambda i: -C[m][i].sum()):
        k = int(C[m][i].sum())
        lo, hi = wilson(k, N)
        ranks.append([m, PROMPTS[i], k, pct(k / N), f"{pct(lo)[:-1]}–{pct(hi)}"])

# 2. How wide: the normal approximation's half-width, in points
widths = [[n] + [f"± {half_up(100 * Z * math.sqrt(p * (1 - p) / n), 1):.1f}" for p in (0.88, 0.65)] for n in (8, 50, 100, 400, 1600)]

# 3. McNemar's exact test: only the queries where the two prompts disagree count
def mcnemar(a, b):
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p
PAIRS = [(G, "letters", "fewshot"), (Q, "letters", "fewshot"), (G, "names", "descriptions"), (Q, "names", "descriptions"),
         (G, "descriptions", "reversed"), (Q, "descriptions", "reversed"), (G, "descriptions", "message-first"),
         (Q, "descriptions", "shuffle2"), (Q, "descriptions", "guard")]
row = lambda m, a: C[m][PROMPTS.index(a)]
tests = []
for m, a, b in PAIRS:
    x, y = row(m, a), row(m, b)
    only_a, only_b, p = mcnemar(x, y)
    tests.append([m, f"{a} → {b}", int(x.sum()), int(y.sum()), only_a, only_b, pval(p)])

# 4. An interval for the difference: paired (one difference per query) and unpaired (two separate samples)
def paired_interval(a, b):
    d = b - a
    se = math.sqrt(d.var(ddof=1) / len(d))
    return d.mean() - Z * se, d.mean() + Z * se
def unpaired_interval(a, b):
    pa, pb = a.mean(), b.mean()
    se = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    return pb - pa - Z * se, pb - pa + Z * se
intervals = []
for m, a, b in PAIRS[:6]:
    x, y = row(m, a), row(m, b)
    (plo, phi), (ulo, uhi) = paired_interval(x, y), unpaired_interval(x, y)
    intervals.append([m, f"{a} → {b}", pts(y.mean() - x.mean()), f"{pts(plo)} to {pts(phi)}", f"{pts(ulo)} to {pts(uhi)}"])

# 5. Choosing the best prompt on half the queries, then checking it on the other half. The splits come from MINSTD, a
# generator simple enough to repeat exactly in the lab's JavaScript.
def minstd(seed):
    x = seed
    while True:
        x = x * 48271 % 2147483647
        yield x
def shuffled(n, rng):
    idx = list(range(n))
    for i in range(n - 1, 0, -1):
        j = next(rng) % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return idx
SPLITS = 1000
winners = []
for m in (G, Q):
    rng, chosen, dev, other = minstd(1), [], [], []
    for _ in range(SPLITS):
        idx = shuffled(N, rng)
        a, b = idx[:N // 2], idx[N // 2:]
        scores = C[m][:, a].sum(axis=1)
        best = int(np.argmax(scores))   # a tie goes to the first prompt in the list
        chosen.append(best)
        dev.append(scores[best] / len(a))
        other.append(C[m][best, b].sum() / len(b))
    top = max(set(chosen), key=lambda i: (chosen.count(i), -i))
    winners.append([m, PROMPTS[top], f"{chosen.count(top) * 100 // SPLITS}%", len(set(chosen)), pct(np.mean(dev)), pct(np.mean(other)),
                    pts(np.mean(dev) - np.mean(other))])

# 6. All 55 pairs of prompts: how many differ at the 5% level, before and after Holm's correction
def holm(ps, alpha=0.05):
    """How many of the p-values are rejected: compare the smallest with alpha / m, the next with alpha / (m - 1), ..."""
    rejected = 0
    for i, p in enumerate(sorted(ps)):
        if p > alpha / (len(ps) - i):
            break
        rejected += 1
    return rejected
many = []
for m in (G, Q):
    ps = [mcnemar(C[m][i], C[m][j])[2] for i in range(len(PROMPTS)) for j in range(i + 1, len(PROMPTS))]
    many.append([m, len(ps), sum(p < 0.05 for p in ps), holm(ps)])

# 7. Planning: queries needed to find a real difference delta 80% of the time (McNemar, 5% two-sided), when the prompts
# disagree on a share d of queries. Normal approximation: b - c has mean n·delta and variance n·d under the null, n·(d - delta²) if not.
def queries_needed(delta, d, z_beta=0.841621):
    return math.ceil((Z * math.sqrt(d) + z_beta * math.sqrt(d - delta ** 2)) ** 2 / delta ** 2)
plan = [[f"{round(100 * delta)} points"] + [queries_needed(delta, d) for d in (0.08, 0.27)] for delta in (0.02, 0.04, 0.10)]

print(json.dumps({
    "Eleven prompts on the same 400 queries: right answers with a 95% interval": ranks,
    "How far a 95% interval reaches either side of the accuracy, in points": widths,
    "Pairs of prompts on the same 400 queries (McNemar's exact test)": tests,
    "The difference between two prompts, in points, with a 95% interval": intervals,
    f"Choosing the best of 11 prompts on 200 queries, then checking it on the other 200 ({SPLITS:,} random splits)": winners,
    "55 pairs of prompts per model: differences at the 5% level": many,
    "Queries needed to detect a difference 80% of the time (McNemar, 5% level)": plan,
}, indent=1, ensure_ascii=False))
