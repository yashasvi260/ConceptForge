"""Module 07, lesson 8: how well each way of describing a topic identifies its intent. Embeds every topic's description
(gemma4:12b names from three prompts, Flan-T5's name, the top-5 c-TF-IDF and KeyBERTInspired words) and the 18 intent
names ("card_arrival" -> "card arrival") with two sentence embedders, and writes the description x intent cosine
similarities. Inputs: data/m07.json and data/recordings/topic-names.json. Run by scripts/record-m07-name-sims.mjs."""
import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer

R = json.load(open("/data/m07.json"))
N = json.load(open("/data/recordings/topic-names.json"))
topics = sorted(R["topics"]["majority"], key=int)
intents = [R["topics"]["majority"][t]["intent"] for t in topics]
assert len(set(intents)) == len(intents), "every topic needs its own majority intent"
gemma = {it["key"]: it["output"].strip() for it in N["items"]}
reps = R["topics"]["representations"]
sources = {
    "gemma_keywords": [gemma[f"name:keywords:{t}"] for t in topics],
    "gemma_docs": [gemma[f"name:docs:{t}"] for t in topics],
    "gemma_both": [gemma[f"name:both:{t}"] for t in topics],
    "flan": [R["flan_names"]["names"][t].strip() for t in topics],
    "ctfidf5": [", ".join(reps["stopwords"]["words"][t][:5]) for t in topics],
    "keybert5": [", ".join(reps["keybert"]["words"][t][:5]) for t in topics],
}
labels = [i.replace("_", " ") for i in intents]
out = {"topics": [int(t) for t in topics], "intents": intents, "labels": labels, "texts": sources, "judges": {}}
for key, name in (("minilm", "sentence-transformers/all-MiniLM-L6-v2"), ("bge_small", "BAAI/bge-small-en-v1.5")):
    m = SentenceTransformer(name, device="cpu")
    L = m.encode(labels, normalize_embeddings=True)
    out["judges"][key] = {"model": name, "sims": {s: np.round(m.encode(txt, normalize_embeddings=True) @ L.T, 4).tolist() for s, txt in sources.items()}}
import sentence_transformers, transformers, torch
out["versions"] = {"sentence-transformers": sentence_transformers.__version__, "transformers": transformers.__version__, "torch": torch.__version__}
json.dump(out, sys.stdout)
