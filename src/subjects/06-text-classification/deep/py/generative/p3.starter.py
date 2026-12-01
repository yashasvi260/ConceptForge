import math

def letter_probs(logprobs):
    """Probabilities over the labels from the first token's log-probabilities. None (not in the top 20) counts as 0."""
    # TODO: exp, then divide by the total
    return [0.0 for _ in logprobs]

def ambiguous_first_tokens(first_tokens, preds):
    """First tokens that led to more than one label: their probability can't be read as a label's probability."""
    # TODO
    return []

r = DATA["llm"]["gemma4:12b"]["names/test"]
print(ambiguous_first_tokens(r["first"], r["pred"]))
