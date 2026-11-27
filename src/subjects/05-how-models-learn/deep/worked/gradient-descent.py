# Worked example for "Gradient descent and the learning rate": three learning rates on a one-weight toy loss,
# then plain SGD on a real tiny character-level GPT (scripts/record-m05-runs.mjs).
import json

def path(lr, steps=4, w=0.0):
    out = [w]
    for _ in range(steps):
        w = w - lr * 2 * (w - 3)          # L(w) = (w − 3)², gradient 2(w − 3)
        out.append(w)
    return out

a, b, c = path(0.1), path(0.5), path(1.1)
toy = [[k, round(a[k], 4), round(b[k], 4), round(c[k], 4)] for k in range(5)]

runs = DATA["m05"]["runs"]["groups"]["sgd_lr"]
real = []
for r in runs:
    at = lambda s: next((e["val"] for e in r["eval"] if e["step"] == s), "—")
    end = f"diverged at step {r['diverged_at'] + 1}" if r["diverged_at"] is not None else r["final_val"]
    real.append([r["lr"], at(100), at(500), end])

print(json.dumps({
    "Gradient descent on L(w) = (w − 3)², starting at w = 0": toy,
    "Plain SGD at six learning rates on a tiny GPT (validation loss)": real,
}))
