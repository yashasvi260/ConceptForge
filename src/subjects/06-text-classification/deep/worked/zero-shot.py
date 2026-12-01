# Worked example for "Zero-shot": three label wordings, two encoders and an NLI model.
import json
D = DATA["m06"]
zs = D["zero_shot"]
wording = [[k, zs["minilm"][k]["texts"][0], zs["minilm"][k]["val"], zs["minilm"][k]["test"], zs["mpnet"][k]["test"]] for k in ("names", "template", "descriptions")]
ladder = [["NLI, label names as hypotheses", D["nli"]["names"]["val"], D["nli"]["names"]["test"]],
          ["NLI, descriptions as hypotheses", D["nli"]["descriptions"]["val"], D["nli"]["descriptions"]["test"]],
          ["MiniLM, descriptions", zs["minilm"]["descriptions"]["val"], zs["minilm"]["descriptions"]["test"]],
          ["MiniLM, class centroids (400 labels)", D["minilm"]["centroid"]["val"], D["minilm"]["centroid"]["test"]],
          ["MiniLM + trained head (400 labels)", D["minilm"]["best"]["val"], D["minilm"]["best"]["test"]]]
print(json.dumps({"Three wordings of the same ten labels": wording, "Zero-shot against methods that use labels": ladder}))
