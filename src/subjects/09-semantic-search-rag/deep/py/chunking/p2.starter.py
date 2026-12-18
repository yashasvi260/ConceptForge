SENT = re.compile(r"[^\s].*?(?:[.!?](?=\s|$)|$)", re.S)

def sentences(text):
    """Naive: split after . ! or ? followed by whitespace, and at newlines. (St. Paul becomes two sentences.)"""
    out = []
    for line in re.finditer(r"[^\n]+", text):
        out += [(line.start() + m.start(), line.start() + m.end()) for m in SENT.finditer(line.group())]
    return out

def sentence_chunks(text, size):
    """Whole sentences in order, packed while the chunk stays within `size` words; a longer sentence stands alone."""
    chunks, cur, n = [], None, 0
    for s, e in sentences(text):
        k = len(text[s:e].split())
        # TODO: if adding this sentence would pass `size` words, close the current chunk first;
        #       then extend the current chunk to e (or start one at s) and add k to its word count
        pass
    if cur:
        chunks.append(cur)
    return chunks

ch = sentence_chunks(ARTICLES["Warsaw"], 128)
print(len(ch), "chunks; first:", ARTICLES["Warsaw"][ch[0][0]:ch[0][1]][:120] if ch else None)
