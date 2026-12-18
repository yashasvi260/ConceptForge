SETTINGS = DATA["chunking"]["settings"]
BUDGETS = DATA["chunking"]["budgets"]  # [128, 256, 512, 1024]
# Each setting's results per question, for "bm25" and "dense": [rank of the first hit (0 = not in the top 50),
#   answer within 128 words?, 256?, 512?, 1024?] (1 = yes).

def take(order, lengths, budget):
    """The chunks passed on: in rank order, while the total words stay within the budget (a chunk that doesn't fit stops it)."""
    out, used = [], 0
    for c in order:
        if used + lengths[c] > budget:
            break
        out.append(c)
        used += lengths[c]
    return out

def hit_at(rows, k):
    """Share of questions with a hit in the top k chunks."""
    return sum(0 < r[0] <= k for r in rows) / len(rows)

def within(rows, words):
    """Share of questions whose answer is passed on within `words` words."""
    return sum(r[1 + BUDGETS.index(words)] for r in rows) / len(rows)

def best(measure, ranker="dense"):
    """The setting id that scores highest on measure(rows)."""
    return max(SETTINGS, key=lambda s: measure(s[ranker]))["id"]

print("best by hit@5:", best(lambda r: hit_at(r, 5)), "| best within 512 words:", best(lambda r: within(r, 512)))
