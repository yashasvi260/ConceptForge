NOANS = decode(E["noAnswer"])  # 100 questions SQuAD wrote to have no answer in these articles

def top_scores(Q):
    """The best cosine each question gets: what dense search would hand back, answerable or not."""
    return []  # TODO: the highest of the 343 cosines, per row of Q

def auc(pos, neg):
    """Chance that a random answerable question's top score beats a random unanswerable one's (ties count half)."""
    return 0.5  # TODO: compare every pair

def refused(scores, cut):
    """How many questions a 'refuse below cut' rule would turn away."""
    return 0  # TODO

A, U = top_scores(QUESTIONS), top_scores(NOANS)
if len(A) and len(U):
    print("AUC", round(auc(A, U), 3))
    cut = sorted(U)[len(U) // 2]
    print(f"refuse below {cut:.3f}: unanswerable {refused(U, cut)} of {len(U)}, answerable {refused(A, cut)} of {len(A)}")
