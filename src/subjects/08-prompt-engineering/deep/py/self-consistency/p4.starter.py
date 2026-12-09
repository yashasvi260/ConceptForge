def agreement(greedy, samples, j):
    """How many of the samples give field j the temperature-0 answer's value; 0 if that answer can't be read."""
    # TODO: greedy and samples are read() results (part 1)
    return len(samples)

def auc(right, wrong):
    """The chance that a right answer's score is higher than a wrong one's; a tie counts half."""
    # TODO: compare every right score with every wrong score
    return 0.5

def caught(scores, ok, budget):
    """Send the budget lowest-scoring answers to review: how many of them are wrong?"""
    # TODO: order the answers by score, lowest first (on a tie, keep their order)
    return 0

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
