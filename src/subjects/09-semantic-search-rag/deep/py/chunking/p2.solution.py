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
        if cur and n + k > size:
            chunks.append(cur)
            cur, n = None, 0
        cur = (cur[0], e) if cur else (s, e)
        n += k
    if cur:
        chunks.append(cur)
    return chunks

ch = sentence_chunks(ARTICLES["Warsaw"], 128)
print(len(ch), "chunks; first:", ARTICLES["Warsaw"][ch[0][0]:ch[0][1]][:120] if ch else None)
