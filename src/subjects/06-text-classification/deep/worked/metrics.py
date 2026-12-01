# Worked example for "Measuring a classifier": the MiniLM + head predictions on the 400 BANKING77 test queries.
import json
import numpy as np
from math import sqrt
D = DATA["m06"]
y, pred = np.array(D["y"]["test"]), np.argmax(D["minilm"]["test_probs"], axis=1)
cm = np.zeros((10, 10), int)
for t, p in zip(y, pred):
    cm[t, p] += 1
rows = []
for k, l in enumerate(D["labels"]):
    tp, pr, ac = int(cm[k, k]), int(cm[:, k].sum()), int(cm[k].sum())
    p, r = tp / pr, tp / ac
    rows.append([l["id"], tp, pr - tp, ac - tp, round(p, 3), round(r, 3), round(2 * p * r / (p + r), 3)])
def wilson(c, n, z=1.96):
    p = c / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c, n, round(c / n, 4), round(m - h, 3), round(m + h, 3)]
print(json.dumps({"MiniLM + head on 400 test queries": rows,
                  "The same accuracy on fewer queries, and a perfect score": [wilson(351, 400), wilson(35, 40), wilson(20, 20)]}))
