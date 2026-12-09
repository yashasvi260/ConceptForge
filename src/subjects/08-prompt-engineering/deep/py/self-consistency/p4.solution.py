def agreement(greedy, samples, j):
    """How many of the samples give field j the temperature-0 answer's value; 0 if that answer can't be read."""
    return 0 if greedy is None else sum(s is not None and s[j] == greedy[j] for s in samples)

def auc(right, wrong):
    """The chance that a right answer's score is higher than a wrong one's; a tie counts half."""
    return sum((r > w) + (r == w) / 2 for r in right for w in wrong) / (len(right) * len(wrong))

def caught(scores, ok, budget):
    """Send the budget lowest-scoring answers to review: how many of them are wrong?"""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    return sum(not ok[i] for i in order[:budget])

# qwen's 512 temperature-0 fields: (agreement, probability or -1 if unreadable, right?)
Q, rows = "qwen2.5-coder:1.5b", []
for c, runs in E["lp"][Q].items():
    for t, (lengths, logprobs) in enumerate(runs):
        outs = E["runs"][Q][c]["out"][t * 4:t * 4 + 4]
        a = [read(o) for o in outs]
        gold = E["task"]["tickets"][t]["gold"]
        for j, key in enumerate(FIELDS):
            p = value_prob(lengths, logprobs, value_span(outs[0], key)) if a[0] else -1.0
            rows.append((agreement(a[0], a[1:], j), p, a[0] is not None and a[0][j] == read(json.dumps(gold))[j]))
ok = [r[2] for r in rows]
for i, name in ((0, "agreement"), (1, "probability")):
    s = [r[i] for r in rows]
    print(name, round(auc([x for x, y in zip(s, ok) if y], [x for x, y in zip(s, ok) if not y]), 3), caught(s, ok, 217), "of", ok.count(False))
