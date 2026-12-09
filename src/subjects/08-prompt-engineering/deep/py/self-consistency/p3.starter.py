import math
import re
VALUE = re.compile(r'"[^"]*"|-?[\d.]+|true|false|null')   # a JSON string, number, true, false or null

def value_span(out, key):
    """(start, end) of the value after the last '"key":' in out, or None. The last: reasoning may write the key earlier."""
    # TODO: find every '"key":' (spaces allowed around the colon), take the last, match VALUE right after it
    return None

def value_prob(lengths, logprobs, span):
    """The probability the model gave the value: exp of the summed log-probabilities of every token that overlaps it."""
    start, end = span
    lp, pos = 0.0, 0                               # pos: where the current token starts in the text
    for n, l in zip(lengths, logprobs):
        # TODO: add l if the token pos .. pos + n overlaps start .. end (a token can begin before the value: ' "fraud')
        pos += n
    return math.exp(lp)

# E and FIELDS come from part 1. Ticket x1, reasoning first, temperature 0 (the answer from lesson 6):
Q = "qwen2.5-coder:1.5b"
out, (lengths, logprobs) = E["runs"][Q]["r0f0c1s0"]["out"][0], E["lp"][Q]["r0f0c1s0"][0]
for key in FIELDS:
    span = value_span(out, key)
    print(key, span and out[span[0]:span[1]], span and round(value_prob(lengths, logprobs, span), 4))
