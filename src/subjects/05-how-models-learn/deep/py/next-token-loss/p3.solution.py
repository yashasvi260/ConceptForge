import math
import numpy as np
b = DATA["train"]["baselines"]
u = DATA["train"]["unigram"]               # each scored token's count in the rest of the book

def uniform_loss(vocab_size):
    """The loss of giving every token the same probability."""
    return math.log(vocab_size)

def unigram_loss(target_counts, total, vocab_size):
    """Mean of -ln p(token) with p = (count + 1) / (total + vocab_size): word counts, no context."""
    p = (np.asarray(target_counts, dtype=float) + 1) / (total + vocab_size)
    return float(-np.log(p).mean())

def bits_per_char(loss_per_token, n_predictions, n_chars):
    """The same total surprise, spread over characters and converted from nats to bits."""
    return loss_per_token * n_predictions / n_chars / math.log(2)

print(uniform_loss(u["vocab"]), unigram_loss(u["target_counts"], u["total"], u["vocab"]))
