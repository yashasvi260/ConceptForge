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
    # TODO: for each window start s0 (0, step, 2·step, …) add (start of word s0, end of its last word);
    #       stop once a window reaches the last word
    return chunks

def contains(chunk, spans):
    """chunk = (article, start, end). A hit only if it holds a WHOLE answer: [article, start, end] inside it."""
    return False  # TODO

def cut_answers(size, overlap):
    """Questions for which no chunk holds a whole answer."""
    chunks = [(a, s, e) for a, t in enumerate(TITLES) for s, e in fixed_chunks(ARTICLES[t], size, overlap)]
    return sum(not any(contains(c, spans) for c in chunks) for spans in GOLD)

print(len(fixed_chunks(ARTICLES["Warsaw"], 64, 0)), "chunks of 64 words in Warsaw")
print("cut answers at 32 words:", cut_answers(32, 0), "without overlap,", cut_answers(32, 0.25), "with 25%")
