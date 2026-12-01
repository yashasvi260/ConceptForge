# Module 06: everything that runs on CPU with encoder (or encoder-decoder) models on the BANKING77 subset.
# Selection (C, zero-shot wording, temperature) happens on the validation split; the test split is only scored.
import base64, json, time, sys
import numpy as np, torch, transformers, sklearn, sentence_transformers
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoModelForSeq2SeqLM

torch.manual_seed(0); torch.set_num_threads(4)
D = json.load(open("/data/banking.json")); L = D["labels"]; ids = [l["id"] for l in L]
S = {s: [q for q in D["queries"] if q["split"] == s] for s in ("train", "val", "test")}
X = {s: [q["text"] for q in v] for s, v in S.items()}; Y = {s: np.array([ids.index(q["label"]) for q in v]) for s, v in S.items()}
log = lambda *a: print(*a, file=sys.stderr, flush=True)
acc = lambda p, s: round(float((np.asarray(p) == Y[s]).mean()), 4)
R = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__, "sentence-transformers": sentence_transformers.__version__, "scikit-learn": sklearn.__version__}, "threads": 4}

def timed(fn, n=50):
    """Median wall time in ms for one query at a time on CPU (first call discarded)."""
    fn(X["test"][0]); ts = []
    for t in X["test"][:n]:
        a = time.perf_counter(); fn(t); ts.append((time.perf_counter() - a) * 1e3)
    return round(float(np.median(ts)), 2)

# --- baselines
R["majority"] = acc(DummyClassifier(strategy="most_frequent").fit(X["train"], Y["train"]).predict(X["test"]), "test")
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); Tr = vec.fit_transform(X["train"])
Cs = [0.01, 0.1, 1, 10, 100, 1000, 10000]
def sweep(tr, va, te):
    rows = []
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=5000).fit(tr, Y["train"])
        rows.append({"C": C, "train": acc(m.predict(tr), "train"), "val": acc(m.predict(va), "val"), "test": acc(m.predict(te), "test")})
    best = max(rows, key=lambda r: (r["val"], -r["C"]))  # highest validation accuracy, then the simplest
    return rows, best, LogisticRegression(C=best["C"], max_iter=5000).fit(tr, Y["train"])
rows, best, m = sweep(Tr, vec.transform(X["val"]), vec.transform(X["test"]))
R["tfidf"] = {"features": Tr.shape[1], "sweep": rows, "best": best, "test_probs": m.predict_proba(vec.transform(X["test"])), "ms": timed(lambda t: m.predict(vec.transform([t])))}
log("tfidf", best)

# --- frozen embeddings + head
E = {}
for key, name in (("minilm", "sentence-transformers/all-MiniLM-L6-v2"), ("mpnet", "sentence-transformers/all-mpnet-base-v2")):
    st = SentenceTransformer(name, device="cpu")
    e = {s: st.encode(X[s], normalize_embeddings=True) for s in X}; E[key] = e
    rows, best, m = sweep(e["train"], e["val"], e["test"])
    R[key] = {"params": sum(p.numel() for p in st.parameters()), "dim": e["train"].shape[1], "head_params": 10 * e["train"].shape[1] + 10, "sweep": rows, "best": best,
              "test_probs": m.predict_proba(e["test"]), "val_probs": m.predict_proba(e["val"]), "ms": timed(lambda t: m.predict(st.encode([t], normalize_embeddings=True)))}
    log(key, best, R[key]["ms"])
    # zero-shot: label texts of three kinds, cosine, no training
    texts = {"names": [l["source"].replace("_", " ") for l in L], "template": [f"A bank customer's message about: {l['source'].replace('_', ' ')}" for l in L], "descriptions": [l["description"] for l in L]}
    R[key]["zero_shot"] = {}
    for k, t in texts.items():
        lv = st.encode(t, normalize_embeddings=True)
        R[key]["zero_shot"][k] = {"texts": t, **{s: acc((e[s] @ lv.T).argmax(1), s) for s in ("val", "test")}, "test_sims": e["test"] @ lv.T}
    cent = np.stack([e["train"][Y["train"] == c].mean(0) for c in range(10)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    R[key]["centroid"] = {s: acc((e[s] @ cent.T).argmax(1), s) for s in ("val", "test")}
    log(key, {k: (v["val"], v["test"]) for k, v in R[key]["zero_shot"].items()}, R[key]["centroid"])
# label budget: n per class, 20 random draws each, C fixed at the full-data choice
budget = []
for n in (1, 2, 4, 8, 16, 32, 40):
    row = {"n": n}
    for key, tr, te, C in (("minilm", E["minilm"]["train"], E["minilm"]["test"], R["minilm"]["best"]["C"]), ("tfidf", None, None, R["tfidf"]["best"]["C"])):
        res = []
        for seed in range(20 if n < 40 else 1):
            g = np.random.default_rng(seed); idx = np.concatenate([g.choice(np.flatnonzero(Y["train"] == c), n, replace=False) for c in range(10)])
            if key == "tfidf":
                v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); a = v.fit_transform([X["train"][i] for i in idx]); b = v.transform(X["test"])
            else: a, b = tr[idx], te
            res.append((LogisticRegression(C=C, max_iter=5000).fit(a, Y["train"][idx]).predict(b) == Y["test"]).mean())
        row[key] = {"mean": round(float(np.mean(res)), 4), "min": round(float(min(res)), 4), "max": round(float(max(res)), 4)}
    budget.append(row); log(row)
R["budget"] = budget

# --- task-specific model: BERT already fine-tuned on all 77 BANKING77 intents by its author (test split only:
# our validation queries are part of BANKING77's training split, so it may have trained on them)
name = "philschmid/BERT-Banking77"; tok = AutoTokenizer.from_pretrained(name); bert = AutoModelForSequenceClassification.from_pretrained(name).eval()
i2l = bert.config.id2label; l2i = {v.lower(): int(k) for k, v in i2l.items()}
cols = [l2i[l["source"]] for l in L] if all(l["source"] in l2i for l in L) else None
log("bert labels", list(i2l.values())[:5], cols)
@torch.no_grad()
def bl(texts): return bert(**tok(texts, return_tensors="pt", padding=True, truncation=True)).logits
if cols:
    z = torch.cat([bl(X["test"][i:i + 32]) for i in range(0, 400, 32)])
    p77 = z.argmax(1).numpy(); p10 = z[:, cols].argmax(1).numpy()
    R["task_specific"] = {"model": name, "params": sum(p.numel() for p in bert.parameters()), "labels": len(i2l), "head_params": sum(p.numel() for p in bert.classifier.parameters()),
        "test_77": round(float(np.mean([cols[y] == p for y, p in zip(Y["test"], p77)])), 4), "test_10": acc(p10, "test"), "test_probs": torch.softmax(z[:, cols], 1).numpy(), "ms": timed(lambda t: bl([t]))}
    log({k: v for k, v in R["task_specific"].items() if k != "test_probs"})
del bert

# --- NLI zero-shot: one premise/hypothesis pair per label
nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu"); ent = {v.lower(): int(k) for k, v in nli.model.config.id2label.items()}["entailment"]
def nli_scores(texts, hyps):
    out = nli.predict([(t, h) for t in texts for h in hyps], batch_size=64); return out[:, ent].reshape(len(texts), len(hyps))
hyps = {"names": [f"This message is about {l['source'].replace('_', ' ')}." for l in L], "descriptions": [l["description"] for l in L]}
R["nli"] = {"params": sum(p.numel() for p in nli.model.parameters())}
for k, h in hyps.items():
    R["nli"][k] = {"hypotheses": h, **{s: acc(nli_scores(X[s], h).argmax(1), s) for s in ("val", "test")}}; log("nli", k, R["nli"][k]["val"], R["nli"][k]["test"])
R["nli"]["ms"] = timed(lambda t: nli_scores([t], hyps["names"]), 20)

# --- Flan-T5 (encoder-decoder), text in / text out
for key, name in (("flan_small", "google/flan-t5-small"), ("flan_base", "google/flan-t5-base")):
    tk = AutoTokenizer.from_pretrained(name); t5 = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
    prompt = lambda t: "Classify the bank customer's message as one of: " + ", ".join(l["source"].replace("_", " ") for l in L) + ".\nMessage: " + t + "\nCategory:"
    @torch.no_grad()
    def gen(texts):
        out = t5.generate(**tk([prompt(t) for t in texts], return_tensors="pt", padding=True), max_new_tokens=12, do_sample=False); return tk.batch_decode(out, skip_special_tokens=True)
    outs = [o for i in range(0, 400, 16) for o in gen(X["test"][i:i + 16])]
    names = {l["source"].replace("_", " "): i for i, l in enumerate(L)}; pred = [names.get(o.strip().lower(), -1) for o in outs]
    R[key] = {"model": name, "params": sum(p.numel() for p in t5.parameters()), "prompt": prompt("{message}"), "test": acc(pred, "test"), "unparsed": sum(p < 0 for p in pred), "pred": pred, "distinct_outputs": len(set(outs)), "ms": timed(lambda t: gen([t]), 20)}
    log(key, {k: v for k, v in R[key].items() if k not in ("pred", "prompt")})

# --- int8 vectors for the browser exercises (x / 127 per component after scaling by the largest absolute value)
Z = np.concatenate([E["minilm"][s] for s in ("train", "val", "test")]); scale = float(np.abs(Z).max()); q = np.round(Z / scale * 127).astype(np.int8)
R["vectors"] = {"model": "sentence-transformers/all-MiniLM-L6-v2", "dim": 384, "scale": scale / 127, "int8_b64": base64.b64encode(q.tobytes()).decode(), "max_error": float(np.abs(q * scale / 127 - Z).max())}
R["label_vectors"] = {k: np.round(SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode(v["texts"], normalize_embeddings=True), 4) for k, v in R["minilm"]["zero_shot"].items()}
def enc(o):
    if isinstance(o, np.ndarray): return np.round(o.astype(float), 4).tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    raise TypeError(type(o))
print(json.dumps(R, default=enc))
