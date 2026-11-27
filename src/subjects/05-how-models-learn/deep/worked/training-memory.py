# Worked example for "The memory cost of training": GPT-2 small measured in training (scripts/record-m05-memory.mjs),
# then 16 bytes per parameter applied to published model sizes.
import json

m = DATA["m05"]["memory"]
s = m["static"]
a512 = next(r for r in m["activations"] if r["tokens"] == 512)
gpt2 = [
    ["weights (fp32)", s["weights_mb"]],
    ["gradients (fp32)", s["grads_mb"]],
    ["AdamW m and v (fp32)", s["adam_mb"]],
    ["activations, 512 tokens", a512["eager_mb"]],
    ["activations, 512 tokens, gradient checkpointing", a512["checkpointing_mb"]],
]
sizes = [[x["name"], x["params"], round(x["params"] * 16 / 1e9, 1), round(x["params"] * 2 / 1e9, 1)] for x in DATA["m05"]["models"]]

print(json.dumps({
    "GPT-2 small in training, measured (MB, batch 1)": gpt2,
    "16 bytes per parameter vs 2 for 16-bit inference (GB)": sizes,
}))
