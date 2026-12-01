# Worked example for "A head on a representation model": one query through the head, and the ready-made models.
import json, base64
import numpy as np
D = DATA["m06"]
y = np.array(D["y"]["test"])
P = np.array(D["minilm"]["test_probs"])
i = next(k for k in range(400) if P[k].argmax() != y[k])
top = np.argsort(-P[i])[:4]
rows = [[D["labels"][int(k)]["id"], round(float(P[i, k]), 4), "true label" if k == y[i] else ""] for k in top]
b = D["bert"]
models = [["MiniLM + head", D["minilm"]["params"], D["minilm"]["head_params"], D["minilm"]["best"]["test"], D["minilm"]["ms"]],
          ["mpnet + head", D["mpnet"]["params"], D["mpnet"]["head_params"], D["mpnet"]["best"]["test"], D["mpnet"]["ms"]],
          ["BERT-Banking77 (best of our 10)", b["params"], b["head_params"], b["test_10"], b["ms"]],
          ["BERT-Banking77 (best of its 77)", b["params"], b["head_params"], b["test_77"], b["ms"]]]
print(json.dumps({"The head's four highest probabilities for \"" + D["texts"]["test"][i] + "\"": rows, "Four ways to get a head": models}))
