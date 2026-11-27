# Worked example for "Batches, epochs and overfitting": real runs of the tiny character-level GPT
# (scripts/record-m05-runs.mjs), Adam lr 0.003.
import json

g = DATA["m05"]["runs"]["groups"]
batch = [[r["batch"], r["steps"], r["final_val"]] for r in g["batch"]]
over = []
for r in g["overfit"]:
    best = min(r["eval"], key=lambda e: e["val"])
    last = r["eval"][-1]
    over.append([r["name"], r["epochs"], best["val"], best["step"], last["train"], last["val"]])

print(json.dumps({
    "The same 3.07 million characters at three batch sizes": batch,
    "3,000 steps on less and less data": over,
}))
