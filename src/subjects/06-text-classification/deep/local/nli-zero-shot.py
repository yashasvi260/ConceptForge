# Zero-shot classification with an NLI cross-encoder: does the message ENTAIL "This message is about ..."?
from sentence_transformers import CrossEncoder

nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu")
print(nli.model.config.id2label)
entail = {v.lower(): int(k) for k, v in nli.model.config.id2label.items()}["entailment"]

message = "My card was stolen yesterday, please block it"
labels = ["a lost or stolen card", "a declined card payment", "a pending transfer", "card delivery"]
scores = nli.predict([(message, f"This message is about {l}.") for l in labels])[:, entail]
for l, s in sorted(zip(labels, scores), key=lambda t: -t[1]):
    print(f"{s:7.2f}  {l}")
print("forward passes:", len(labels), "(one per label)")
