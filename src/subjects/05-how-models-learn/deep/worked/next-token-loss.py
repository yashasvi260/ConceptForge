# Worked example for "The next-token objective and cross-entropy": real GPT-2 small numbers on the opening of
# Pride and Prejudice (scripts/record-m05-training.mjs).
import json, math

t = DATA["m05"]["train"]
rows = t["objective"]["rows"]
examples = [[repr(r["input"]), repr(r["target"]), r["p_target"], r["loss"]] for r in rows[:8]]

b = t["baselines"]
ladder = []
for key, name in [("uniform", "uniform guess (ln V)"), ("untrained", "untrained GPT-2"), ("shuffled", "trained GPT-2, words shuffled"),
                  ("unigram", "word counts from the rest of the book"), ("trained", "trained GPT-2")]:
    ppl = math.exp(b[key])
    ladder.append([name, b[key], round(ppl) if ppl > 100 else round(ppl, 1)])

print(json.dumps({
    "The first 8 of 25 training examples in one sentence": examples,
    "Five losses on the same 1,023 predictions": ladder,
}))
