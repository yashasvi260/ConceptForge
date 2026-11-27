import math
import numpy as np
b = DATA["train"]["baselines"]
u = DATA["train"]["unigram"]               # each scored token's count in the rest of the book

def uniform_loss(vocab_size):
    """The loss of giving every token the same probability."""
    # TODO
    return 0.0

def unigram_loss(target_counts, total, vocab_size):
    """Mean of -ln p(token) with p = (count + 1) / (total + vocab_size): word counts, no context."""
    # TODO
    return 0.0

def bits_per_char(loss_per_token, n_predictions, n_chars):
    """The same total surprise, spread over characters and converted from nats to bits."""
    # TODO
    return 0.0

print(uniform_loss(u["vocab"]), unigram_loss(u["target_counts"], u["total"], u["vocab"]))
