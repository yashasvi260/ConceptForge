# A classification report on all 77 intents of BANKING77, for the simplest strong baseline: TF-IDF + logistic regression.
import csv, io, urllib.request
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"

def load(name):
    rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(BASE + name).read().decode())))
    return [r["text"] for r in rows], [r["category"] for r in rows]

x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
clf = LogisticRegression(C=10, max_iter=2000).fit(vec.fit_transform(x_train), y_train)
pred = clf.predict(vec.transform(x_test))

rep = classification_report(y_test, pred, output_dict=True)
print(len(x_train), "training and", len(x_test), "test queries")
print("accuracy", round(rep["accuracy"], 4), " macro F1", round(rep["macro avg"]["f1-score"], 4), " weighted F1", round(rep["weighted avg"]["f1-score"], 4))
names = [k for k in rep if k not in ("accuracy", "macro avg", "weighted avg")]
for k in sorted(names, key=lambda k: rep[k]["f1-score"])[:5]:
    r = rep[k]
    print(f"  {k:36s} precision {r['precision']:.2f}  recall {r['recall']:.2f}  F1 {r['f1-score']:.2f}")
cm = confusion_matrix(y_test, pred, labels=names)
np.fill_diagonal(cm, 0)
i, j = np.unravel_index(cm.argmax(), cm.shape)
print("most common mistake:", names[i], "->", names[j], cm[i, j], "times")
