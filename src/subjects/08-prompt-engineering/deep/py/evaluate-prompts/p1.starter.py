import functools, math, re
Z = 1.959964   # 95% of a normal distribution lies within Z standard deviations of its mean

def wilson(k, n):
    """The 95% Wilson interval of k right answers out of n, as (low, high)."""
    p = k / n
    # TODO: the centre moves towards 1/2 by Z²/2n, and the half-width adds Z²/4n² to p(1 - p)/n; both divide by 1 + Z²/n
    return p, p

def table(model):
    """Every prompt as (prompt, right, low, high), most right first; a tie keeps the order of PROMPTS."""
    # TODO: count each prompt's right answers and add its interval
    return [(p, 0, 0.0, 1.0) for p in PROMPTS]

# Given: the answers read as in lessons 2 and 4 (none counts as an answer for guard), 1 for each query answered right
M, I = DATA["m06"], DATA["instructions"]
L = M["labels"]
Y = [L[t] for t in M["test"]["y"]]
PROMPTS = ["bare", "names", "descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3", "message-first", "guard", "letters", "fewshot"]
def label(answer, allow_none):
    found = [(m.start(), l) for l in L + ["none"] * allow_none if (m := re.search(r"(?<![a-z_])" + l.replace("_", "[_ ]") + r"(?![a-z_])", answer.lower()))]
    return min(found)[1] if found else None
def letter(out):
    s = re.sub(r"[.\s]+$", "", out)
    return L["ABCDEFGHIJ".index(s)] if s and s in "ABCDEFGHIJ" else None
@functools.cache
def correct(model, prompt):
    outs = M["runs"][model][prompt]["out"] if prompt in ("letters", "fewshot") else I["runs"][model][prompt + "/test"]["out"]
    return [int((letter(o) if prompt in ("letters", "fewshot") else label(o, prompt == "guard")) == y) for o, y in zip(outs, Y)]

for p, k, lo, hi in table("qwen2.5-coder:1.5b")[:4]:
    print(f"{p:14} {k} of {len(Y)}  95% interval {100 * lo:.1f}-{100 * hi:.1f}%")
print("8 of 8 right:", [round(x, 3) for x in wilson(8, 8)])
