# Worked example for the recap: Module 05 in seven measurements (all from this module's recordings), and the
# mini-project's model and baselines computed from its real text (scripts/record-m05-recap.mjs).
import json
import math
from collections import Counter

d = DATA["m05"]
g = d["runs"]["groups"]
base = d["train"]["baselines"]
sgd = {r["name"]: r for r in g["sgd_lr"]}
adam = {r["name"]: r for r in g["optim"]}
over = g["overfit"][0]
best_over = min(e["val"] for e in over["eval"])
s = d["memory"]["static"]
top = max(r["budget"] for r in d["scaling"]["runs"])
e = math.floor(math.log10(top))
top_s = f"{top / 10 ** e:g} × 10{str(e).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}"
best_top = min((r for r in d["scaling"]["runs"] if r["budget"] == top), key=lambda r: r["val"])

module = [
    ["loss on Pride and Prejudice's first page: GPT-2 vs a uniform guess (step 1)", f"{base['trained']} vs {base['uniform']}"],
    ["largest gap between p − y and autograd at GPT-2's logits (step 2)", f"{d['train']['grad_at_logits']['max_abs_diff']}"],
    ["tiny GPT with plain SGD: lr 1.0 vs lr 3.0 (step 3)", f"{sgd['SGD lr 1.0']['final_val']} vs diverged at step {sgd['SGD lr 3.0']['diverged_at']}"],
    ["same 1,500 steps: SGD lr 1.0 vs Adam lr 0.003 (step 4)", f"{sgd['SGD lr 1.0']['final_val']} vs {adam['Adam lr 0.003']['final_val']}"],
    ["20,000 characters for 307 epochs: best vs final validation (step 5)", f"{best_over} vs {over['final_val']}"],
    ["GPT-2 small in training: bytes per parameter for weights, gradients and AdamW (step 6)", f"{(s['weights_mb'] + s['grads_mb'] + s['adam_mb']) * 2 ** 20 / s['params']:.2f}"],
    [f"best model size in our sweep at {top_s} FLOPs (step 7)", f"{best_top['params']:,} parameters on {best_top['tokens']:,} characters"],
]

text, val = d["recap"]["train"], d["recap"]["val"]
chars = sorted(set(text + val))
V, K, D, H = len(chars), 8, 16, 128
shapes = [["E", f"{V} × {D}", V * D], ["W1", f"{K * D} × {H}", K * D * H], ["b1", f"{H}", H], ["W2", f"{H} × {V}", H * V], ["b2", f"{V}", V]]
shapes.append(["total", "", sum(r[2] for r in shapes)])

counts = Counter(text)
unigram = -sum(math.log((counts[c] + 1) / (len(text) + V)) for c in val) / len(val)
baselines = [["uniform over the 82 characters (ln 82)", round(math.log(V), 4)], ["character frequencies of the training text", round(unigram, 4)]]

print(json.dumps({
    "Module 05 in seven measurements": module,
    "The mini-project's model, tensor by tensor": shapes,
    "What the trained model has to beat (nats per held-out character)": baselines,
}))
