import base64
import numpy as np
v = DATA["vectors"]

def check_shapes(ns):
    assert [a.shape for a in ns["load_vectors"](v)] == [(400, 384), (200, 384), (400, 384)]

def check_unit_length(ns):
    for a in ns["load_vectors"](v):
        n = np.linalg.norm(a, axis=1)
        assert np.allclose(n, 1, atol=0.01), f"MiniLM vectors are normalised: every length is about 1, got {n.min():.2f} to {n.max():.2f}"
