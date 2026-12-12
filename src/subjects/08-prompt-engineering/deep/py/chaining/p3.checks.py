E = DATA["extraction"]
C, T = E["chain"], E["task"]["tickets"]
X1 = ("fraud", 300, "GBP", True)

def check_reply(ns):
    rc = ns["reply_check"]
    for i, t in enumerate(T):
        got = rc(C["replies"][i], t["text"], ns["read"](E["runs"]["gemma4:12b"]["r1f1c0s1"]["out"][i * 4]))
        assert got == [], f"{t['id']}: gemma's recorded reply passes every check, got {got}"
    got = rc("We have blocked your card. A refund of £50 is on its way.", T[0]["text"], X1)
    assert got == ["amount missing", "a number not in the message"], f"a reply about £50 to a £300 fraud: {got}"
    assert rc("Thanks for waiting! We will update your email today.", T[4]["text"], ("account", None, None, False)) == [], \
        "a sentence can end with ! or ?"
    assert rc("We have blocked your card after the £300 payment.", T[0]["text"], X1) == ["not two sentences"]

def check_run(ns):
    G, Q = E["runs"]["gemma4:12b"]["r1f1c0s1"]["out"], E["runs"]["qwen2.5-coder:1.5b"]["r1f1c0s1"]["out"]
    step1 = lambda runs: lambda m: runs[[t["text"] for t in T].index(m) * 4]
    step2 = lambda p: C["replies"][C["prompts"].index(p)]
    for i, t in enumerate(T):
        assert ns["run"](t["text"], step1(G), step2) == ("sent", C["replies"][i]), f"{t['id']}: gemma's chain sends its recorded reply"
    calls = []
    out = [ns["run"](t["text"], step1(Q), lambda p: calls.append(p) or "We are on it. You will hear from us today.") for t in T]
    stopped = ("to a person", ["currency not in the message"])
    assert out[2] == out[4] == stopped, f"qwen's x3 (a USD it made up) and x5 (the string NULL) stop after step 1: {out[2]}, {out[4]}"
    assert len(calls) == 6, f"step 2 must run only on the 6 answers that pass the checks, ran {len(calls)} times"
    got = ns["run"](T[0]["text"], step1(G), lambda p: "We are sorry about the £30. We will refund it.")
    assert got == ("to a person", ["amount missing", "a number not in the message"]), f"a reply with the wrong amount: {got}"
