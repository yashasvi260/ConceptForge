import numpy as np

def ranks(S):
    """S[t][u]: similarity of topic t's description to intent u. Where topic t's own intent (u = t) ranks: 1 = best."""
    # TODO: count, per row, the intents more similar than the diagonal one
    return np.ones(len(S), dtype=int)

def summary(S):
    """Topics whose description is closest to their own intent, the mean rank, and the mean similarity to it."""
    # TODO
    return 0, 0.0, 0.0

S = [[0.9, 0.2, 0.1], [0.5, 0.4, 0.3], [0.1, 0.6, 0.7]]
print(ranks(S), summary(S))
