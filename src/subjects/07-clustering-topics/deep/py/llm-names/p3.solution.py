import numpy as np

def ranks(S):
    """S[t][u]: similarity of topic t's description to intent u. Where topic t's own intent (u = t) ranks: 1 = best."""
    S = np.asarray(S)
    own = np.diag(S)
    return (S > own[:, None]).sum(axis=1) + 1

def summary(S):
    """Topics whose description is closest to their own intent, the mean rank, and the mean similarity to it."""
    r = ranks(S)
    return int((r == 1).sum()), float(r.mean()), float(np.diag(np.asarray(S)).mean())

S = [[0.9, 0.2, 0.1], [0.5, 0.4, 0.3], [0.1, 0.6, 0.7]]
print(ranks(S), summary(S))
