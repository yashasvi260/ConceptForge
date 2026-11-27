# Worked example for "Adam, weight decay and schedules": Adam's first steps on a real gradient stream from the tiny
# character-level GPT (scripts/record-m05-runs.mjs), and the optimiser settings three real models published.
import json, math

gs = DATA["m05"]["runs"]["groups"]["streams"]["output bias of 'e'"]
lr, b1, b2, eps = 0.003, 0.9, 0.999, 1e-8
m = v = 0.0
rows = []
for t, g in enumerate(gs[:5], start=1):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    step = lr * (m / (1 - b1 ** t)) / (math.sqrt(v / (1 - b2 ** t)) + eps)
    rows.append([t, g, round(m, 6), round(v, 8), round(-1.0 * g, 6), round(-step, 6)])

# Quoted from the papers (verified 2026-11-27, docs/research/part1-sources.md):
# GPT-3: Brown et al. 2020, Table 2.1 and Appendix B. Llama 2: Touvron et al. 2023, Table 1 and §2.2.
# Llama 3: Llama 3 Herd of Models 2024, §3.4.1 (betas, weight decay and clipping not stated there).
published = [
    ["GPT-3 175B", "Adam", "0.6 × 10⁻⁴", "0.95", "375M tokens", "cosine to 10% over 260B tokens", "0.1", "1.0"],
    ["Llama 2 7B", "AdamW", "3.0 × 10⁻⁴", "0.95", "2,000 steps", "cosine to 10%", "0.1", "1.0"],
    ["Llama 3 405B", "AdamW", "8 × 10⁻⁵", "not stated", "8,000 steps", "cosine to 8 × 10⁻⁷ over 1.2M steps", "not stated", "not stated"],
]

print(json.dumps({
    "Adam's first 5 steps on a real gradient (output bias of 'e', lr 0.003) vs SGD at lr 1.0": rows,
    "What three real pre-training runs used": published,
}))
