# Frozen sentence embeddings + logistic regression, on all 77 intents of BANKING77.
import csv, io, urllib.request
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"

def load(name):
    rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(BASE + name).read().decode())))
    return [r["text"] for r in rows], [r["category"] for r in rows]

x, y = load("train.csv")
x_test, y_test = load("test.csv")
x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=0.1, stratify=y, random_state=0)

st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
E_tr, E_va, E_te = (st.encode(t, normalize_embeddings=True) for t in (x_tr, x_va, x_test))
best = None
for C in (1, 10, 100):
    clf = LogisticRegression(C=C, max_iter=3000).fit(E_tr, y_tr)
    va = clf.score(E_va, y_va)
    print(f"C = {C:>3}: train {clf.score(E_tr, y_tr):.4f}  validation {va:.4f}")
    if best is None or va > best[0]:
        best = (va, C, clf)
print(f"chosen on validation: C = {best[1]};  test accuracy, scored once: {best[2].score(E_te, y_test):.4f}")
print("trained weights:", best[2].coef_.size + best[2].intercept_.size)
