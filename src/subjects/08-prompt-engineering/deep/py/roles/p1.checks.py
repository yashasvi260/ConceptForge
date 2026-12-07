I, M = DATA["instructions"], DATA["m06"]
DESC, FEW = I["prompts"]["descriptions"], M["prompts"]["fewshot"]
INSTR = DESC.split("\n\nMessage: {message}")[0]
FEW_INSTR, rest = FEW.split("\n\nExamples:\n")
lines = rest.split("\n\nMessage: {message}")[0].split("\n")
EXAMPLES = [(lines[i][len("Message: "):], lines[i + 1][len("Letter: "):]) for i in range(0, len(lines), 2)]
TEXT = M["test"]["texts"][7]

def check_one_user_message(ns):
    got = ns["build_messages"](INSTR, TEXT, layout="user")
    want = [{"role": "user", "content": DESC.replace("{message}", TEXT)}]
    assert got == want, f"layout user must reproduce lesson 2's descriptions prompt exactly:\n{got!r}\nwanted\n{want!r}"

def check_examples_inline(ns):
    got = ns["build_messages"](FEW_INSTR, TEXT, EXAMPLES, layout="user", indicator="Letter:")
    want = FEW.replace("{message}", TEXT)
    assert len(got) == 1 and got[0]["content"] == want, "examples inline must reproduce Module 06's few-shot prompt exactly"

def check_system_and_turns(ns):
    got = ns["build_messages"](FEW_INSTR, TEXT, EXAMPLES, indicator="Letter:")
    assert len(got) == 2 * len(EXAMPLES) + 2, f"1 system + 2 per example + 1 request = {2 * len(EXAMPLES) + 2} messages, got {len(got)}"
    assert got[0] == {"role": "system", "content": FEW_INSTR}, "the system message is the instructions alone"
    assert [m["role"] for m in got[1:-1]] == ["user", "assistant"] * len(EXAMPLES), "examples alternate user, assistant"
    assert got[1]["content"] == f"Message: {EXAMPLES[0][0]}\nLetter:" and got[2]["content"] == EXAMPLES[0][1], \
        f"an example's user turn asks like the real request and its assistant turn is the answer alone: {got[1:3]!r}"
    assert got[-1] == {"role": "user", "content": f"Message: {TEXT}\nLetter:"}, "the last message is the request"

def check_no_examples(ns):
    got = ns["build_messages"](INSTR, TEXT)
    assert got == [{"role": "system", "content": INSTR}, {"role": "user", "content": f"Message: {TEXT}\nCategory:"}], got
