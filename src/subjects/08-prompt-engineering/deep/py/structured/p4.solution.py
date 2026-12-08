import math

def mask(prefix, top, schema):
    """The (token, probability) pairs the schema allows after prefix, renormalised over the allowed ones."""
    allowed = [(t, math.exp(lp)) for t, lp in top if can_continue(prefix + t, schema)]
    return [(t, p / sum(q for _, q in allowed)) for t, p in allowed]

def overrides(steps, schema):
    """Steps whose written token isn't the model's own top choice because the schema ruled that choice out:
    (step number from 1, text so far, the model's top token, the token written)."""
    found, text = [], ""
    for i, (token, _, top) in enumerate(steps, 1):
        if token != top[0][0] and not can_continue(text + top[0][0], schema):
            found.append((i, text, top[0][0], token))
        text += token
    return found

steps = DATA["extraction"]["steps"]["qwen2.5-coder:1.5b"]["r0f1c0s1:x7"]
print(mask("".join(t for t, _, _ in steps[:3]), steps[3][2], SCHEMA))
print(overrides(steps, SCHEMA))
