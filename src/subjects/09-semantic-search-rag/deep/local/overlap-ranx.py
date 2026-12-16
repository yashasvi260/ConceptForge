# The lesson's word-overlap ranker on ALL of SQuAD 2.0 dev (1,204 paragraphs, every answerable question), scored by an
# independent library (ranx). With one relevant paragraph per question, MAP equals MRR: compare the two lines.
import json, random, re, urllib.request
from ranx import Qrels, Run, evaluate

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
data = json.load(urllib.request.urlopen(URL))["data"]
docs, qrels, questions = [], {}, {}
for a in data:
    for p in a["paragraphs"]:
        pid = f"p{len(docs)}"
        docs.append(p["context"])
        for q in p["qas"]:
            if not q["is_impossible"]:
                questions[q["id"]] = q["question"]
                qrels[q["id"]] = {pid: 1}

STOP = set("a an the of in on at to for from by with and or is are was were be been do does did what which who whom whose when where why how that this these those it its as than into".split())
words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP}
doc_words = [words(d) for d in docs]
order = list(range(len(docs)))
random.Random(9).shuffle(order)
tiebreak = {d: i / len(docs) for i, d in enumerate(order)}  # below 1, so it only reorders equal scores

run = {}
for qid, text in questions.items():
    q = words(text)
    scores = {f"p{i}": len(q & w) - tiebreak[i] for i, w in enumerate(doc_words)}
    run[qid] = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:100])

print(len(docs), "paragraphs,", len(questions), "answerable questions")
res = evaluate(Qrels(qrels), Run(run), ["hit_rate@1", "recall@10", "precision@10", "mrr", "map", "ndcg@10"])
for k, v in res.items():
    print(f"{k:13s} {v:.3f}")
