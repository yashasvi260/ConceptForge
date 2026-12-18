import re
# The 10 articles as long texts: their paragraphs in order, joined by a newline.
ARTICLES = {}
for d in DATA["docs"]:
    ARTICLES[d["title"]] = ARTICLES[d["title"]] + "\n" + d["text"] if d["title"] in ARTICLES else d["text"]
TITLES = list(ARTICLES)
# Each question's answers as [article number, start, end] in article characters.
GOLD = DATA["chunking"]["goldSpans"]

def fixed_chunks(text, size, overlap):
    """Windows of `size` words, each starting size × (1 − overlap) words after the last. Returns (start, end) characters."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    step = max(1, round(size * (1 - overlap)))
    chunks = []
    for s0 in range(0, len(words), step):
        chunks.append((words[s0][0], words[min(s0 + size, len(words)) - 1][1]))
        if s0 + size >= len(words):
            break
    return chunks

def contains(chunk, spans):
    """chunk = (article, start, end). A hit only if it holds a WHOLE answer: [article, start, end] inside it."""
    return any(chunk[0] == a and chunk[1] <= s and e <= chunk[2] for a, s, e in spans)

def cut_answers(size, overlap):
    """Questions for which no chunk holds a whole answer."""
    chunks = [(a, s, e) for a, t in enumerate(TITLES) for s, e in fixed_chunks(ARTICLES[t], size, overlap)]
    return sum(not any(contains(c, spans) for c in chunks) for spans in GOLD)

print(len(fixed_chunks(ARTICLES["Warsaw"], 64, 0)), "chunks of 64 words in Warsaw")
print("cut answers at 32 words:", cut_answers(32, 0), "without overlap,", cut_answers(32, 0.25), "with 25%")
