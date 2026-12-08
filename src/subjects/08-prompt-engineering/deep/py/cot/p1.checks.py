GSM = DATA["gsm8k"]
EX = [{"question": "Ann has 2 apples and buys 3. How many?", "solution": "She has 2 + 3 = 5 apples.", "answer": 5}]

def check_zero_shot(ns):
    assert ns["zero_shot"]("How many?") == "Q: How many?\nA: The answer (arabic numerals) is", repr(ns["zero_shot"]("How many?"))
    assert ns["zero_shot_cot"]("How many?") == "Q: How many?\nA: Let's think step by step.", repr(ns["zero_shot_cot"]("How many?"))

def check_answer_prompt(ns):
    got = ns["answer_prompt"]("How many?", "  2 + 3 = 5 apples.\n")
    assert got == "Q: How many?\nA: Let's think step by step. 2 + 3 = 5 apples.\nTherefore, the answer (arabic numerals) is", repr(got)

def check_few_shot(ns):
    got = ns["few_shot"]("How many now?", EX)
    assert got == "Q: Ann has 2 apples and buys 3. How many?\nA: She has 2 + 3 = 5 apples.\nThe answer is 5.\n\nQ: How many now?\nA:", repr(got)
    got = ns["few_shot"]("How many now?", EX, cot=False)
    assert got == "Q: Ann has 2 apples and buys 3. How many?\nA: The answer is 5.\n\nQ: How many now?\nA:", f"without cot, only the answer: {got!r}"

def check_real(ns):
    q = GSM["test"][0]["question"]
    with_cot, without = ns["few_shot"](q, GSM["examples"]), ns["few_shot"](q, GSM["examples"], cot=False)
    assert with_cot.count("Q: ") == 9 and with_cot.endswith(f"Q: {q}\nA:"), "8 examples, then the question"
    assert (len(without), len(with_cot)) == (1744, 3100), f"characters without and with the 8 solutions: {len(without)}, {len(with_cot)}"
