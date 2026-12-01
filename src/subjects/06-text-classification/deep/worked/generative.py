# Worked example for "Classification by prompting": every recorded prompt and model, and Flan-T5.
import json
import numpy as np
D = DATA["m06"]
rows = []
for m, runs in D["llm"].items():
    for k in ("names", "descriptions", "letters", "fewshot"):
        r = runs[k + "/test"]
        rows.append([m, k, round(float(np.mean(np.array(r["pred"]) == np.array(D["y"]["test"]))), 4), int(sum(p < 0 for p in r["pred"])), r["prompt_tokens"], r["ms"]])
few = np.bincount([p for p in D["llm"]["qwen2.5-coder:1.5b"]["fewshot/test"]["pred"] if p >= 0], minlength=10)
t5 = [[v["model"], v["params"], v["test"], v["unparsed"], v["distinct_outputs"], v["ms"]] for v in (D["flan"]["small"], D["flan"]["base"])]
print(json.dumps({"Four prompts, two models, 400 test queries": rows,
                  "Flan-T5 on the same queries (CPU)": t5,
                  "qwen2.5-coder:1.5b, few-shot: how often it answered each letter (40 would be right)": [["ABCDEFGHIJ"[i], int(n)] for i, n in enumerate(few)]}))
