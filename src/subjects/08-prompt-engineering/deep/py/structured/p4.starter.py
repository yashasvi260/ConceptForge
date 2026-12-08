import math

def mask(prefix, top, schema):
    """The (token, probability) pairs the schema allows after prefix, renormalised over the allowed ones."""
    # TODO: keep the tokens t of top (pairs of token and log-probability) for which can_continue(prefix + t, schema);
    # turn log-probabilities into probabilities and divide each by their sum
    return [(t, math.exp(lp)) for t, lp in top]

def overrides(steps, schema):
    """Steps whose written token isn't the model's own top choice because the schema ruled that choice out:
    (step number from 1, text so far, the model's top token, the token written)."""
    # TODO: walk the steps (token, log-probability, top) keeping the text so far
    return []

steps = DATA["extraction"]["steps"]["qwen2.5-coder:1.5b"]["r0f1c0s1:x7"]
print(mask("".join(t for t, _, _ in steps[:3]), steps[3][2], SCHEMA))
print(overrides(steps, SCHEMA))
