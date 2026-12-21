"""Builds Module 09's lesson data (src/subjects/09-semantic-search-rag/data/lesson.json) from squad.json.
Deterministic computation only, no models: judgments, a naive word-overlap ranker and its rankings.
   python3 -I scripts/make-m09-lesson-data.py
Standard library only, so the same tokeniser and ranker run unchanged in the browser exercises (Pyodide)."""
import json, math, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "src/subjects/09-semantic-search-rag/data"
squad = json.loads((DIR / "squad.json").read_text())
docs, queries = squad["docs"], squad["queries"]

# The tokeniser and stop list are part of the lesson: lesson 2 (BM25) reuses them.
STOP = set("a an the of in on at to for from by with and or is are was were be been do does did what which who whom whose when where why how that this these those it its as than into".split())
def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())
def content_words(text):
    return {t for t in tokens(text) if t not in STOP}

# Ties are common (scores are small whole numbers): break them by one fixed shuffle of the documents, the same for every
# query, so no ranker is helped by the order SQuAD lists paragraphs in.
TIEBREAK = list(range(len(docs)))
random.Random(9).shuffle(TIEBREAK)
POS = {d: i for i, d in enumerate(TIEBREAK)}

doc_words = [content_words(d["text"]) for d in docs]
def overlap_ranking(question):
    q = content_words(question)
    scores = [len(q & w) for w in doc_words]
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], POS[i]))
    return order, scores

def loose(q):
    """Other paragraphs that contain an answer's text: our looser, graded judgment (grade 1; the gold paragraph is 2)."""
    texts = {a["text"] for a in q["answers"]}
    return [i for i, d in enumerate(docs) if str(i) != q["doc"] and any(t in d["text"] for t in texts)]

rows = []
for q in queries:
    order, scores = overlap_ranking(q["question"])
    gold = int(q["doc"])
    rank = {d: r + 1 for r, d in enumerate(order)}
    l = loose(q)
    rows.append({
        "qid": q["qid"], "q": q["question"], "gold": gold, "answers": sorted({a["text"] for a in q["answers"]}),
        "loose": l, "goldRank": rank[gold], "looseRanks": sorted(rank[i] for i in l),
        "top": order[:10], "topScores": [scores[i] for i in order[:10]],
        "goldScore": scores[gold], "qWords": len(content_words(q["question"])),
        # For best- and worst-case tie-breaking: paragraphs scoring above the gold one, and level with it (gold included).
        "above": sum(1 for s in scores if s > scores[gold]), "tied": sum(1 for s in scores if s == scores[gold]),
    })

# ---- Lesson 2: BM25 (Lucene's idf, the classic (k1 + 1) tf factor; each distinct query term counted once). ----
# idf * (tf part), grouped like that everywhere (labs, exercises): exact ties then stay exact and the shuffle breaks them.
doc_tokens = [[t for t in tokens(d["text"]) if t not in STOP] for d in docs]
avgdl = sum(map(len, doc_tokens)) / len(docs)
index = {}  # term -> {doc: tf}
for i, toks in enumerate(doc_tokens):
    for t in toks:
        index.setdefault(t, {}).setdefault(i, 0)
        index[t][i] += 1
def idf(t):
    df = len(index.get(t, {}))
    return math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
def bm25_scores(question, k1=1.2, b=0.75):
    scores = [0.0] * len(docs)
    for t in sorted(content_words(question)):
        w = idf(t)
        for i, tf in index.get(t, {}).items():
            scores[i] += w * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc_tokens[i]) / avgdl)))
    return scores
def ranking(scores):
    return sorted(range(len(docs)), key=lambda i: (-scores[i], POS[i]))

K1S = [0, 0.25, 0.5, 0.75, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
BS = [0, 0.25, 0.5, 0.75, 1.0]
grid = []
for k1 in K1S:
    for b in BS:
        ranks = []
        for q in queries:
            sc = bm25_scores(q["question"], k1, b)
            g = int(q["doc"])
            ranks.append(1 + sum(1 for i, x in enumerate(sc) if x > sc[g] or (x == sc[g] and POS[i] < POS[g])))
        sm = lambda rs: {"hit1": sum(r == 1 for r in rs), "hit10": sum(r <= 10 for r in rs), "rr": round(sum(1 / r for r in rs), 6)}
        # Sums over the questions (divide by 250 or 500): half A is the first 250 in file order, half B the rest.
        grid.append({"k1": k1, "b": b, "all": sm(ranks), "A": sm(ranks[:250]), "B": sm(ranks[250:]), "ranks": ranks})

bm25_rows = []
for q in queries:
    sc = bm25_scores(q["question"])
    order = ranking(sc)
    g = int(q["doc"])
    bm25_rows.append({"goldRank": order.index(g) + 1, "top": order[:10], "topScores": [round(sc[i], 4) for i in order[:10]],
                      "tied": sum(1 for x in sc if x == sc[g])})

# A crude plural fix ("normans" -> "norman"), measured rather than assumed: the lesson reports it.
def strip_s(t):
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
s_tokens = [[strip_s(t) for t in toks] for toks in doc_tokens]
s_avg = sum(map(len, s_tokens)) / len(docs)
s_index = {}
for i, toks in enumerate(s_tokens):
    for t in toks:
        s_index.setdefault(t, {}).setdefault(i, 0)
        s_index[t][i] += 1
s_ranks = []
for q in queries:
    sc = [0.0] * len(docs)
    for t in sorted({strip_s(t) for t in content_words(q["question"])}):
        p = s_index.get(t, {})
        w = math.log(1 + (len(docs) - len(p) + 0.5) / (len(p) + 0.5))
        for i, tf in p.items():
            sc[i] += w * (tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(s_tokens[i]) / s_avg)))
    g = int(q["doc"])
    s_ranks.append(1 + sum(1 for i, x in enumerate(sc) if x > sc[g] or (x == sc[g] and POS[i] < POS[g])))

grid_ranks = {(g["k1"], g["b"]): g.pop("ranks") for g in grid}

# ---- Lesson 3: dense retrieval with all-MiniLM-L6-v2 (vectors from scripts/make-m09-embeddings.mjs). ----
# int8 codes, one scale per vector; cosine on re-normalised vectors needs no scale. Ties are practically absent, but
# the same shuffle breaks any, as for the other rankers.
import array, base64
emb = json.loads((DIR / "embeddings.json").read_text())
def decode(b64):
    codes = array.array("b", base64.b64decode(b64))
    dim = emb["dim"]
    rows = [codes[i:i + dim] for i in range(0, len(codes), dim)]
    return [[x / n for x in r] for r in rows for n in [math.sqrt(sum(x * x for x in r))]]
D_VEC, Q_VEC, N_VEC = decode(emb["docs"]), decode(emb["queries"]), decode(emb["noAnswer"])
def cosines(qv):
    return [sum(map(float.__mul__, qv, d)) for d in D_VEC]
dense_rows = []
for q, qv in zip(queries, Q_VEC):
    sc = cosines(qv)
    order = ranking(sc)
    g = int(q["doc"])
    ans = min(a["start"] for a in q["answers"])
    dense_rows.append({"goldRank": order.index(g) + 1, "top": order[:10], "topScores": [round(sc[i], 4) for i in order[:10]],
                       "goldScore": round(sc[g], 4),
                       # the gold paragraph is longer than the model reads and the answer starts past the cut
                       "unseen": ans >= emb["readChars"][g]})
no_answer = []
for q, qv in zip(squad["noAnswer"], N_VEC):
    sc = cosines(qv)
    order = ranking(sc)
    src = int(q["doc"])
    no_answer.append({"q": q["question"], "doc": src, "top": order[:3], "topScores": [round(sc[i], 4) for i in order[:3]],
                      "srcRank": order.index(src) + 1})
# ---- Lesson 4: chunking. The 10 articles become long documents (paragraphs joined by a newline) and chunkers cut them
# again. A chunk is a hit when it contains a whole answer at the gold position (character offsets, not string match:
# 41% of answers' text also occurs elsewhere). BM25 here; dense rankings come from scripts/make-m09-chunk-vectors.mjs,
# which embeds the chunks this script writes to .cache/m09-chunks.json (run this script, then that one, then this again).
articles, para_start = [], {}
for i, d in enumerate(docs):
    if not articles or articles[-1]["title"] != d["title"]:
        articles.append({"title": d["title"], "text": ""})
    art = articles[-1]
    if art["text"]:
        art["text"] += "\n"
    para_start[i] = (len(articles) - 1, len(art["text"]))
    art["text"] += d["text"]
# Each answerable question's gold answers as (article, start, end) in article characters.
gold_spans = []
for q in queries:
    a_i, off = para_start[int(q["doc"])]
    gold_spans.append([(a_i, off + a["start"], off + a["start"] + len(a["text"])) for a in q["answers"]])

WORD = re.compile(r"\S+")
def fixed_chunks(text, size, overlap):
    """Windows of `size` words; each starts size × (1 − overlap) words after the last. (start, end) in characters."""
    w = [m.span() for m in WORD.finditer(text)]
    step = max(1, round(size * (1 - overlap)))
    out = []
    for s0 in range(0, len(w), step):
        out.append((w[s0][0], w[min(s0 + size, len(w)) - 1][1]))
        if s0 + size >= len(w):
            break
    return out
SENT = re.compile(r"[^\s].*?(?:[.!?](?=\s|$)|$)", re.S)
def sentences(text):
    """Naive split after . ! or ? followed by whitespace, and at newlines. Abbreviations (St. Paul) split wrongly."""
    out = []
    for line_m in re.finditer(r"[^\n]+", text):
        for m in SENT.finditer(line_m.group()):
            out.append((line_m.start() + m.start(), line_m.start() + m.end()))
    return out
def sentence_chunks(text, size):
    """Whole sentences packed in order while the chunk stays within `size` words; a longer sentence is a chunk alone."""
    out, cur, n = [], None, 0
    for st, en in sentences(text):
        k = len(WORD.findall(text[st:en]))
        if cur and n + k > size:
            out.append(cur); cur, n = None, 0
        cur = (cur[0], en) if cur else (st, en)
        n += k
    if cur:
        out.append(cur)
    return out
def paragraph_chunks(a_i):
    return [(off, off + len(docs[i]["text"])) for i, (aa, off) in para_start.items() if aa == a_i]

CHUNKINGS = [{"id": f"fixed-{n}-{int(o * 100)}", "kind": "fixed", "size": n, "overlap": o} for n in (32, 64, 128, 256) for o in (0, 0.25, 0.5)]
CHUNKINGS += [{"id": f"sent-{n}", "kind": "sentences", "size": n, "overlap": 0} for n in (64, 128, 256)]
CHUNKINGS += [{"id": "para", "kind": "paragraphs", "size": None, "overlap": 0}, {"id": "article", "kind": "articles", "size": None, "overlap": 0}]
# The article title in front of every chunk ("Warsaw: ..."), tried on three of them.
TITLED = ["fixed-64-0", "fixed-128-0", "para"]
def chunk_spans(c):
    """[(article, start, end)] over all 10 articles, in order."""
    out = []
    for a_i, art in enumerate(articles):
        t = art["text"]
        sp = (fixed_chunks(t, c["size"], c["overlap"]) if c["kind"] == "fixed" else sentence_chunks(t, c["size"]) if c["kind"] == "sentences"
              else paragraph_chunks(a_i) if c["kind"] == "paragraphs" else [(0, len(t))])
        out += [(a_i, st, en) for st, en in sp]
    return out
def chunk_text(ch, titled=False):
    a_i, st, en = ch
    return (articles[a_i]["title"] + ": " if titled else "") + articles[a_i]["text"][st:en]
def is_hit(ch, spans):
    return any(ch[0] == a and ch[1] <= s0 and e0 <= ch[2] for a, s0, e0 in spans)

BUDGETS = [128, 256, 512, 1024]
def evaluate(order_per_q, chunks):
    """First-hit rank (0 = none in the list) and, per word budget, whether a hit is among the top chunks that fit.
    Chunks are taken in rank order while the words passed on stay within the budget: a chunk longer than the budget
    never fits (a whole article can't be passed in 1,024 words)."""
    lens = [len(WORD.findall(articles[a]["text"][s0:e0])) for a, s0, e0 in chunks]
    out = []
    for order, spans in zip(order_per_q, gold_spans):
        first = next((r + 1 for r, c in enumerate(order) if is_hit(chunks[c], spans)), 0)
        bud = []
        for B in BUDGETS:
            used, ok = 0, False
            for r, c in enumerate(order):
                if used + lens[c] > B:
                    break
                used += lens[c]
                if is_hit(chunks[c], spans):
                    ok = True
                    break
            bud.append(ok)
        out.append({"first": first, "budget": bud})
    return out, lens

def bm25_rank(chunk_texts, k1=1.2, b=0.75, depth=50):
    toks = [[t for t in tokens(x) if t not in STOP] for x in chunk_texts]
    avg = sum(map(len, toks)) / len(toks)
    idx = {}
    for i, ts in enumerate(toks):
        for t in ts:
            idx.setdefault(t, {}).setdefault(i, 0)
            idx[t][i] += 1
    n = len(toks)
    res = []
    for q in queries:
        sc = [0.0] * n
        for t in sorted(content_words(q["question"])):
            p = idx.get(t, {})
            w = math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for i, tf in p.items():
                sc[i] += w * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks[i]) / avg)))
        res.append(sorted(range(n), key=lambda i: (-sc[i], i))[:depth])  # ties: earlier chunk first
    return res

CACHE = ROOT / ".cache"
CACHE.mkdir(exist_ok=True)
all_chunks = {c["id"]: chunk_spans(c) for c in CHUNKINGS}
(CACHE / "m09-chunks.json").write_text(json.dumps({
    "configs": [{"id": c["id"] + ("+title" if t else ""), "texts": [chunk_text(ch, t) for ch in all_chunks[c["id"]]]}
                for c in CHUNKINGS for t in ([False, True] if c["id"] in TITLED else [False])],
    "queries": [q["question"] for q in queries],
}))
dense_cache = CACHE / "m09-chunk-rankings.json"
dense_rank = json.loads(dense_cache.read_text()) if dense_cache.exists() else None

chunking = []
for c in CHUNKINGS:
    ch = all_chunks[c["id"]]
    for titled in ([False, True] if c["id"] in TITLED else [False]):
        cid = c["id"] + ("+title" if titled else "")
        texts = [chunk_text(x, titled) for x in ch]
        bm, lens = evaluate(bm25_rank(texts), ch)
        dn = evaluate(dense_rank["rankings"][cid], ch)[0] if dense_rank and cid in dense_rank["rankings"] else None
        cut = sum(not any(is_hit(x, spans) for x in ch) for spans in gold_spans)
        chunking.append({**c, "id": cid, "titled": titled, "nChunks": len(ch), "words": sum(lens),
                         "overModel": dense_rank["truncated"][cid] if dense_rank else None,
                         "meanWords": round(sum(lens) / len(lens), 1), "cut": cut,
                         "bm25": [[r["first"], *map(int, r["budget"])] for r in bm],
                         "dense": [[r["first"], *map(int, r["budget"])] for r in dn] if dn else None})
    print("chunking", c["id"], len(ch), "chunks", "cut", chunking[-1]["cut"])

# ---- Lesson 5: vector indexes. Exact search against an HNSW graph (Malkov & Yashunin 2018, Algorithms 1, 2 and 4)
# built over the 343 paragraph vectors. Cosines are summed in a plain loop, in the same order as the browser's
# (data/vectorIndex.ts), so both compute the same doubles and walk the same graph. Levels come from a seeded RNG and
# are shipped, with the links, so the browser only searches. Cost is counted in comparisons (similarities computed),
# which doesn't depend on the machine.
def dot_loop(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s
IX_N = len(D_VEC)
IX_DD = [[dot_loop(a, b) for b in D_VEC] for a in D_VEC]
IX_QD = [[dot_loop(q, d) for d in D_VEC] for q in Q_VEC]
IX_K, IX_EFC, IX_SEED = 10, 40, 5
IX_MS, IX_EFS = [2, 4, 8, 16], [10, 16, 32, 64, 128]

def search_layer(sim, eps, ef, links, keep=None, walk=None):
    """Best-first search of one layer (Algorithm 2): expand the best unexpanded candidate until it is worse than the
    worst of the ef results kept. Returns (results best first as (sim, id), comparisons). keep: only these may be
    results, but the walk goes through the rest; walk: only these may be visited at all."""
    visited, n = set(eps), len(eps)
    C = sorted(((sim(e), e) for e in eps), reverse=True)
    W = [c for c in C if keep is None or keep(c[1])]
    while C:
        sc, c = C.pop(0)
        if len(W) >= ef and sc < W[-1][0]:
            break
        for e in links[c]:
            if e in visited or (walk is not None and not walk(e)):
                continue
            visited.add(e)
            n += 1
            se = sim(e)
            if len(W) < ef or se > W[-1][0]:
                C.append((se, e))
                C.sort(reverse=True)
                if keep is None or keep(e):
                    W.append((se, e))
                    W.sort(reverse=True)
                    if len(W) > ef:
                        W.pop()
    return W, n

def select_neighbours(cands, m, pair):
    """Algorithm 4's heuristic: take candidates best first, keeping one only if it is more similar to the new
    element than to every neighbour already kept (so links point in different directions)."""
    out = []
    for s, e in sorted(cands, reverse=True):
        if all(s > pair(e, r) for r in out):
            out.append(e)
            if len(out) == m:
                break
    return out

def build_hnsw(M):
    rng = random.Random(IX_SEED)
    mL = 1 / math.log(M)
    levels = [int(-math.log(1 - rng.random()) * mL) for _ in range(IX_N)]
    links = [[[] for _ in range(IX_N)] for _ in range(max(levels) + 1)]
    entry, top = 0, levels[0]
    pair = lambda a, b: IX_DD[a][b]
    for i in range(1, IX_N):
        sim = lambda j: IX_DD[i][j]
        ep = [entry]
        for lc in range(top, levels[i], -1):          # above the new element's level: greedy, one result
            ep = [search_layer(sim, ep, 1, links[lc])[0][0][1]]
        for lc in range(min(top, levels[i]), -1, -1):  # its own layers: efConstruction results, M links
            W, _ = search_layer(sim, ep, IX_EFC, links[lc])
            links[lc][i] = select_neighbours(W, M, pair)
            cap = 2 * M if lc == 0 else M
            for e in links[lc][i]:
                links[lc][e].append(i)
                if len(links[lc][e]) > cap:         # too many links now: reselect among them
                    links[lc][e] = select_neighbours([(IX_DD[e][x], x) for x in links[lc][e]], cap, pair)
            ep = [w[1] for w in W]
        if levels[i] > top:
            entry, top = i, levels[i]
    return {"levels": levels, "entry": entry, "links": links}

def hnsw_search(g, qi, ef, keep=None, walk=None, k=None):
    """Greedy through the upper layers, then ef-wide search of layer 0. Returns (ids best first, comparisons)."""
    sim = lambda j: IX_QD[qi][j]
    ep, n = [g["entry"]], 0
    for lc in range(len(g["links"]) - 1, 0, -1):
        W, c = search_layer(sim, ep, 1, g["links"][lc])
        n += c
        ep = [W[0][1]]
    W, c = search_layer(sim, ep, max(ef, IX_K if k is None else k), g["links"][0], keep, walk)
    return [e for _, e in W], n + c

def exact_top(qi, allowed=range(IX_N), k=IX_K):
    return sorted(allowed, key=lambda j: (-IX_QD[qi][j], j))[:k]

ix_gold = [int(q["doc"]) for q in queries]
ix_exact = [exact_top(qi) for qi in range(len(Q_VEC))]
graphs, sweep, greedy_top1 = {}, {}, {}
for M in IX_MS:
    g = graphs[M] = build_hnsw(M)
    ix_rows = []
    for ef in IX_EFS:
        hits = comps = gold_hits = 0
        for qi in range(len(Q_VEC)):
            res, n = hnsw_search(g, qi, ef)
            res = res[:IX_K]
            hits += len(set(res) & set(ix_exact[qi]))
            comps += n
            gold_hits += ix_gold[qi] in res
        ix_rows.append([ef, hits, comps, gold_hits])
    sweep[M] = ix_rows
    greedy_top1[M] = sum(hnsw_search(g, qi, 1, k=1)[0][0] == ix_exact[qi][0] for qi in range(len(Q_VEC)))

# Filters: only some paragraphs may be returned. "article": the gold paragraph's own article (a search scoped to one
# document); "random10" and "random3": a fixed random 10% and 3% (say, what one user may see), unrelated to topic.
ix_titles = [d["title"] for d in docs]
FILTER_SETS = {"random10": sorted(random.Random(11).sample(range(IX_N), 34)),
               "random3": sorted(random.Random(12).sample(range(IX_N), 10))}
def allowed_for(fname, qi):
    if fname == "article":
        return {j for j in range(IX_N) if ix_titles[j] == ix_titles[ix_gold[qi]]}
    return set(FILTER_SETS[fname])
FILTER_M, FILTER_EFS = 8, [10, 32, 100]
filters = {}
for fname in ["article", "random10", "random3"]:
    filters[fname] = {}
    for ef in FILTER_EFS:
        agg = {v: [0, 0, 0] for v in ("pre", "post", "keep", "drop")}  # [results returned, of the exact top 10, comparisons]
        for qi in range(len(Q_VEC)):
            allowed = allowed_for(fname, qi)
            truth = set(exact_top(qi, allowed))
            inside = lambda e: e in allowed
            res = {"pre": (exact_top(qi, allowed), len(allowed))}
            full, n = hnsw_search(graphs[FILTER_M], qi, ef)
            res["post"] = ([e for e in full if e in allowed][:IX_K], n)        # search, then drop what isn't allowed
            r, n = hnsw_search(graphs[FILTER_M], qi, ef, keep=inside)          # walk everything, keep only allowed
            res["keep"] = (r[:IX_K], n)
            r, n = hnsw_search(graphs[FILTER_M], qi, ef, keep=inside, walk=inside)  # never step on a filtered node
            res["drop"] = (r[:IX_K], n)
            for v, (r, n) in res.items():
                agg[v][0] += len(r)
                agg[v][1] += len(set(r) & truth)
                agg[v][2] += n
        filters[fname][str(ef)] = agg

# A 2-D map for drawing: the first two principal components of the paragraph vectors (power iteration, deflated).
ix_mean = [sum(col) / IX_N for col in zip(*D_VEC)]
ix_X = [[x - m for x, m in zip(r, ix_mean)] for r in D_VEC]
def principal(X, prev):
    v = [1.0 / math.sqrt(len(X[0]))] * len(X[0])
    for _ in range(100):
        s = [dot_loop(r, v) for r in X]
        w = [sum(s[i] * X[i][j] for i in range(len(X))) for j in range(len(v))]
        for p in prev:
            pw = dot_loop(p, w)
            w = [a - pw * b for a, b in zip(w, p)]
        nrm = math.sqrt(dot_loop(w, w))
        v = [a / nrm for a in w]
    return v
pc1 = principal(ix_X, [])
pc2 = principal(ix_X, [pc1])
ix_xy = [[round(dot_loop(r, pc1), 4), round(dot_loop(r, pc2), 4)] for r in ix_X]

# ---- Lesson 6: hybrid search. BM25 (lesson 2) and dense (IX_QD: the same plain-loop cosines as the browser) fused
# three ways: a weighted sum of raw, min-max or z-scored scores (normalised over all 343 paragraphs, or over each
# ranker's top N only, as a system that fetches N from each would), and reciprocal rank fusion (Cormack et al. 2009).
# Means and spreads are summed in plain loops, like the browser's data/hybrid.ts (Python's sum() compensates and
# would give different doubles). Ties are broken by the shared shuffle, as for every ranker.
def loop_sum(xs):
    t = 0.0
    for x in xs:
        t += x
    return t
def norm_minmax(s):
    lo, hi = min(s), max(s)
    return [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in s]
def norm_z(s):
    m = loop_sum(s) / len(s)
    sd = math.sqrt(loop_sum([(x - m) * (x - m) for x in s]) / len(s))
    return [(x - m) / sd if sd > 0 else 0.0 for x in s]
NORMS = {"raw": lambda s: s, "minmax": norm_minmax, "z": norm_z}
def ranks_of(scores):
    r = [0] * len(scores)
    for i, d in enumerate(ranking(scores)):
        r[d] = i + 1
    return r
def gold_rank(scores, g):
    return 1 + sum(1 for i, x in enumerate(scores) if x > scores[g] or (x == scores[g] and POS[i] < POS[g]))
HY_B = [bm25_scores(q["question"]) for q in queries]
HY_D = IX_QD
HY_BR, HY_DR = [ranks_of(s) for s in HY_B], [ranks_of(s) for s in HY_D]
HY_G = [int(q["doc"]) for q in queries]
def weighted(norm, alpha, qi, depth=None):
    """alpha × dense + (1 − alpha) × BM25, each normalised; with depth, only each ranker's top depth (others score 0)."""
    def side(s, r):
        if depth is None:
            return NORMS[norm](s)
        top = [i for i in range(len(s)) if r[i] <= depth]
        n = NORMS[norm]([s[i] for i in top])
        out = [0.0] * len(s)
        for i, x in zip(top, n):
            out[i] = x
        return out
    d, b = side(HY_D[qi], HY_DR[qi]), side(HY_B[qi], HY_BR[qi])
    return [alpha * x + (1 - alpha) * y for x, y in zip(d, b)]
def rrf(qi, k=60, depth=None, w_dense=0.5):
    """Reciprocal rank fusion: 1/(k + rank) from each ranker that lists the paragraph (in its top depth, if given).
    The weights are doubled so that w_dense = 0.5 is plain RRF."""
    out = []
    for i in range(len(docs)):
        rb, rd = HY_BR[qi][i], HY_DR[qi][i]
        sb = 1 / (k + rb) if depth is None or rb <= depth else 0.0
        sd = 1 / (k + rd) if depth is None or rd <= depth else 0.0
        out.append(2 * (1 - w_dense) * sb + 2 * w_dense * sd if w_dense != 0.5 else sb + sd)
    return out
def sums(ranks):
    s = lambda rs: [sum(r == 1 for r in rs), sum(r <= 10 for r in rs), round(loop_sum([1 / r for r in rs]), 6)]
    return {"all": s(ranks), "A": s(ranks[:250]), "B": s(ranks[250:])}
def fused_ranks(f):
    return [gold_rank(f(qi), HY_G[qi]) for qi in range(len(queries))]

HY_ALPHAS = [i / 20 for i in range(21)]
HY_KS = [0, 1, 5, 10, 20, 60, 100, 1000]
HY_DEPTHS = [10, 50, 100]
hy_sweep = {n: [sums(fused_ranks(lambda qi, n=n, a=a: weighted(n, a, qi))) for a in HY_ALPHAS] for n in NORMS}
hy_k = [sums(fused_ranks(lambda qi, k=k: rrf(qi, k))) for k in HY_KS]
hy_depth = {"minmax": [sums(fused_ranks(lambda qi, d=d: weighted("minmax", 0.5, qi, d))) for d in HY_DEPTHS],
            "z": [sums(fused_ranks(lambda qi, d=d: weighted("z", 0.5, qi, d))) for d in HY_DEPTHS],
            "rrf": [sums(fused_ranks(lambda qi, d=d: rrf(qi, 60, d))) for d in HY_DEPTHS]}
HY_WS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
hy_wrrf = [sums(fused_ranks(lambda qi, w=w: rrf(qi, 60, None, w))) for w in HY_WS]
# Gold ranks of the main methods, for the paired comparisons (and to pin the browser).
hybrid_out = {
    "alphas": HY_ALPHAS, "ks": HY_KS, "depths": HY_DEPTHS, "ws": HY_WS,
    "sweep": hy_sweep, "rrfK": hy_k, "depth": hy_depth, "wrrf": hy_wrrf,
    "ranks": {
        "bm25": [HY_BR[qi][HY_G[qi]] for qi in range(len(queries))],
        "dense": [HY_DR[qi][HY_G[qi]] for qi in range(len(queries))],
        "raw": fused_ranks(lambda qi: weighted("raw", 0.5, qi)),
        "minmax": fused_ranks(lambda qi: weighted("minmax", 0.5, qi)),
        "z": fused_ranks(lambda qi: weighted("z", 0.5, qi)),
        "rrf": fused_ranks(lambda qi: rrf(qi, 60)),
    },
    "bm25Top": [round(max(s), 4) for s in HY_B],
    "denseTop": [round(max(s), 4) for s in HY_D],
}

index_out = {
    "k": IX_K, "efConstruction": IX_EFC, "seed": IX_SEED, "Ms": IX_MS, "efs": IX_EFS,
    "graphs": {str(M): g for M, g in graphs.items()},
    "sweep": {str(M): r for M, r in sweep.items()},
    "exactGoldHits": sum(ix_gold[qi] in ix_exact[qi] for qi in range(len(Q_VEC))),
    "greedyTop1": {str(M): v for M, v in greedy_top1.items()},
    "filterM": FILTER_M, "filterEfs": FILTER_EFS, "filterSets": FILTER_SETS, "filters": filters,
    "xy": ix_xy,
}

out = {
    "hybrid": hybrid_out,
    "index": index_out,
    "chunking": {"budgets": BUDGETS, "titled": TITLED, "denseModel": dense_rank["model"] if dense_rank else None,
                 "articles": [{"title": a["title"], "words": len(WORD.findall(a["text"]))} for a in articles],
                 "goldSpans": gold_spans, "settings": chunking},
    "bm25": {"k1": 1.2, "b": 0.75, "avgdl": avgdl, "nTerms": len(index), "K1S": K1S, "BS": BS,
             "grid": grid, "rows": bm25_rows,
             "stripS": {"hit1": sum(r == 1 for r in s_ranks), "hit10": sum(r <= 10 for r in s_ranks), "rr": round(sum(1 / r for r in s_ranks), 6)}},
    "dense": {"model": emb["model"], "maxWordPieces": emb["maxWordPieces"], "docPieces": emb["docPieces"],
              "readChars": emb["readChars"], "rows": dense_rows, "noAnswer": no_answer},
    "source": squad["source"],
    "licence": squad["licence"],
    "stop": sorted(STOP),
    "tiebreakSeed": 9,
    "tiebreak": TIEBREAK,
    "nDocs": len(docs),
    "docs": [{"title": d["title"], "para": d["para"], "text": d["text"]} for d in docs],
    "queries": rows,
}
(DIR / "lesson.json").write_text(json.dumps(out, separators=(",", ":")))

# Summary to read before writing the lesson.
N = len(docs)
def summary(ranks):
    hit = lambda k: sum(r <= k for r in ranks) / len(ranks)
    return {"hit1": hit(1), "hit5": hit(5), "hit10": hit(10), "hit50": hit(50), "mrr": sum(1 / r for r in ranks) / len(ranks)}
print("docs", N, "queries", len(rows))
print("overlap", {k: round(v, 3) for k, v in summary([r["goldRank"] for r in rows]).items()})
H = sum(1 / i for i in range(1, N + 1))
print("random expected hit@10", round(10 / N, 4), "MRR", round(H / N, 4))
print("queries with loose docs", sum(bool(r["loose"]) for r in rows), "mean loose", round(sum(len(r["loose"]) for r in rows) / len(rows), 2))
print("gold tied with others", sum(r["tied"] > 1 for r in rows), "gold score 0", sum(r["goldScore"] == 0 for r in rows))
print("loose ranked above gold", sum(any(x < r["goldRank"] for x in r["looseRanks"]) for r in rows))
print("size KB", round((DIR / "lesson.json").stat().st_size / 1024))

b = [r["goldRank"] for r in out["bm25"]["rows"]]
print("bm25 default", {k: round(v, 3) for k, v in summary(b).items()})
print("bm25 gold tied", sum(r["tied"] > 1 for r in out["bm25"]["rows"]), "avgdl", round(avgdl, 1), "terms", len(index))
ov = [r["goldRank"] for r in rows]
print("bm25 better rank", sum(x < y for x, y in zip(b, ov)), "worse", sum(x > y for x, y in zip(b, ov)), "same", sum(x == y for x, y in zip(b, ov)))
print("hit1 discordant: bm25 only", sum(x == 1 and y != 1 for x, y in zip(b, ov)), "overlap only", sum(y == 1 and x != 1 for x, y in zip(b, ov)))
bestA = max(grid, key=lambda g: g["A"]["rr"])
print("best on A", bestA["k1"], bestA["b"], "A MRR", round(bestA["A"]["rr"] / 250, 3), "B MRR", round(bestA["B"]["rr"] / 250, 3),
      "| default B MRR", round(next(g for g in grid if g["k1"] == 1.2 and g["b"] == 0.75)["B"]["rr"] / 250, 3))

d = [r["goldRank"] for r in out["dense"]["rows"]]
print("dense", {k: round(v, 3) for k, v in summary(d).items()})
print("dense better rank", sum(x < y for x, y in zip(d, b)), "worse", sum(x > y for x, y in zip(d, b)),
      "| hit1 dense only", sum(x == 1 and y != 1 for x, y in zip(d, b)), "bm25 only", sum(y == 1 and x != 1 for x, y in zip(d, b)))
print("either in top 10", sum(x <= 10 or y <= 10 for x, y in zip(d, b)), "truncated docs", sum(p > 256 for p in emb["docPieces"]),
      "answers past the cut", sum(r["unseen"] for r in out["dense"]["rows"]))

ix = out["index"]
for M in ix["Ms"]:
    print("hnsw M", M, "layers", len(ix["graphs"][str(M)]["links"]), "greedy top1", ix["greedyTop1"][str(M)],
          [(ef, h / 5000, round(c / 500), g / 500) for ef, h, c, g in ix["sweep"][str(M)]])
print("exact gold hit@10", ix["exactGoldHits"] / 500)
for f, byef in ix["filters"].items():
    for ef, agg in byef.items():
        print("filter", f, "ef", ef, {v: (a[0] / 500, a[1] / 5000, round(a[2] / 500)) for v, a in agg.items()})

hy = out["hybrid"]
for name, rs in hy["ranks"].items():
    print("hybrid", name, {k: round(v, 3) for k, v in summary(rs).items()})
for n in ["raw", "minmax", "z"]:
    print("sweep", n, [(a, round(c["all"][2] / 500, 3)) for a, c in zip(hy["alphas"], hy["sweep"][n])])
print("rrf k", [(k, c["all"]) for k, c in zip(hy["ks"], hy["rrfK"])])
