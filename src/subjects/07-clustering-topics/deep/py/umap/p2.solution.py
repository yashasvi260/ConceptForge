import numpy as np

def knn(X, k):
    """Each point's k nearest points by cosine distance, itself first: (indices, distances), both n × k."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = 1 - Xn @ Xn.T
    idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(D, idx, axis=1)

def membership(idx, d, rho, sigma):
    """Directed weights: W[i, j] = exp(-max(0, d_ij - rho_i) / sigma_i) for each neighbour j of i (not i itself)."""
    W = np.zeros((len(idx), len(idx)))
    for i in range(len(idx)):
        for j, dij in zip(idx[i, 1:], d[i, 1:]):
            W[i, j] = np.exp(-max(0.0, dij - rho[i]) / sigma[i])
    return W

def fuzzy_union(W):
    """Symmetric graph: keep an edge if either direction has it, P(a or b) = a + b - a·b."""
    return W + W.T - W * W.T

idx = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
d = np.array([[0.0, 1, 3], [0, 1, 2], [0, 2, 3]])
W = membership(idx, d, rho=np.array([1.0, 1, 2]), sigma=np.array([1.0, 1, 1]))
print(np.round(W, 3), np.round(fuzzy_union(W), 3), sep="\n")
