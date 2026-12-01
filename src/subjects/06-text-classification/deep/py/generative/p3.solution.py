import math

def letter_probs(logprobs):
    """Probabilities over the labels from the first token's log-probabilities. None (not in the top 20) counts as 0."""
    p = [0.0 if x is None else math.exp(x) for x in logprobs]
    total = sum(p)
    return [x / total for x in p]

def ambiguous_first_tokens(first_tokens, preds):
    """First tokens that led to more than one label: their probability can't be read as a label's probability."""
    seen = {}
    for t, p in zip(first_tokens, preds):
        seen.setdefault(t, set()).add(p)
    return sorted(t for t, s in seen.items() if len(s) > 1)

r = DATA["llm"]["gemma4:12b"]["names/test"]
print(ambiguous_first_tokens(r["first"], r["pred"]))
