E = DATA["extraction"]
TRUTH = [(t["gold"]["category"], t["gold"]["amount"], t["gold"]["currency"], t["gold"]["urgent"]) for t in E["task"]["tickets"]]

def check_read(ns):
    a = ns["read"]('{"category": "card", "amount": 100, "currency": "gbp", "urgent": false}')
    b = ns["read"]('```json\n{"category": "card", "amount": 100.0, "currency": "GBP", "urgent": false}\n```')
    assert a == b == ("card", 100, "GBP", False), f"the same answer, written two ways, must read the same: {a} vs {b}"
    assert ns["read"]('{"category": "card"}') is None, "an answer missing fields can't be read"

def check_vote(ns):
    assert ns["vote"](["fraud", "card", "card"]) == "card", "two votes beat one"
    assert ns["vote"](["fraud", "card", "card", "fraud"]) == "fraud", "a tie goes to the value seen first"
    assert ns["vote"]([None, None, 50]) is None, "None (no amount) is a value like any other"
    assert ns["vote"]([]) == "no answer"
    assert ns["votes"]([("card", None, None, True), None, ("fraud", 50, "EUR", True)], 1) == [None, 50], \
        "an unreadable answer has no vote; a null amount does"

def check_real(ns):
    runs = E["runs"]["qwen2.5-coder:1.5b"]
    right = [0] * 4
    for c in runs:
        for t in range(8):
            answers = [ns["read"](runs[c]["out"][t * 4 + s]) for s in range(1, 4)]
            for j in range(4):
                right[j] += ns["vote"](ns["votes"](answers, j)) == TRUTH[t][j]
    assert right == [87, 124, 117, 112], f"qwen, the 3 samples' vote, fields right of 128 (category, amount, currency, urgent): {right}"
