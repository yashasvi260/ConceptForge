GSM = DATA["gsm8k"]["test"]

def check_numbers(ns):
    assert ns["numbers"]("She paid $1,200 for 3.5 kg, or .75 of it, a 20% rise") == [1200, 3.5, 0.75, 20], ns["numbers"]("She paid $1,200 for 3.5 kg, or .75 of it, a 20% rise")
    assert ns["numbers"]("It fell to -4 degrees") == [-4], "a minus sign right before a number"
    assert ns["first_number"]("no numbers") is None and ns["last_number"]("no numbers") is None

def check_read_answer(ns):
    r = ns["read_answer"]
    assert r("5 + 6 = 11 balls. The answer is 11.") == 11
    assert r("The answer is $1,200. That was 4 months of rent.") == 1200, "the marked answer wins over a later number"
    assert r("So he runs 180 / 12 = 15 miles") == 15, "no marker: the last number"
    assert r("the ANSWER IS 7, not 9") == 7, "ignore case"

def check_real(ns):
    first = sum(ns["first_number"](p["solution"]) == p["answer"] for p in GSM)
    last = sum(ns["last_number"](p["solution"]) == p["answer"] for p in GSM)
    marked = sum(ns["read_answer"](p["solution"] + f"\nThe answer is {p['answer']}.") == p["answer"] for p in GSM)
    assert (first, last, marked) == (5, 196, 200), f"first number, last number, marked answer right on the 200 reference solutions: {first}, {last}, {marked}"
