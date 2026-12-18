import base64
import numpy as np
E = DATA["emb"]

def decode(b64):
    """int8 codes (one scale per vector, not stored) → one unit-length row per text."""
    codes = np.frombuffer(base64.b64decode(b64), dtype=np.int8).astype(np.float64).reshape(-1, E["dim"])
    return codes / np.linalg.norm(codes, axis=1, keepdims=True)

DOCS = decode(E["docs"])          # 343 paragraphs × 384
QUESTIONS = decode(E["queries"])  # 500 answerable questions × 384

def search(qv, k=10):
    """Indices of the k paragraphs most similar to the unit vector qv, best first."""
    cos = DOCS @ qv
    return [int(i) for i in np.argsort(-cos, kind="stable")[:k]]

q = DATA["queries"][0]
print(q["q"], "→ gold", q["gold"], "| top 3:", search(QUESTIONS[0], 3))
