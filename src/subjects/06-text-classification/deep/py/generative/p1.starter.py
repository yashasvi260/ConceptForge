import re

def parse_label(answer, labels):
    """Index of the label the model answered, or -1. Ignores case, surrounding spaces, quotes and final punctuation."""
    # TODO
    return -1

def accuracy(preds, truth):
    """Share of correct answers. Unparsable answers (-1) count as wrong, not as missing."""
    # TODO
    return 0.0

labels = [l["id"] for l in DATA["labels"]]
print(parse_label(" Arrival. ", labels), parse_label("pending", labels))
