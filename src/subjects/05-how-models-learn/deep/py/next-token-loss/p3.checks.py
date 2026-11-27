import math
b = DATA["train"]["baselines"]
u = DATA["train"]["unigram"]

def check_uniform(ns):
    got = ns["uniform_loss"](50257)
    assert abs(got - b["uniform"]) < 1e-4, f"ln 50,257 = {b['uniform']}, got {got}"
    assert abs(ns["uniform_loss"](2) - math.log(2)) < 1e-12, "a fair coin: ln 2 nats"

def check_unigram(ns):
    got = ns["unigram_loss"](u["target_counts"], u["total"], u["vocab"])
    assert abs(got - b["unigram"]) < 1e-3, f"word counts from the rest of the book score {b['unigram']} on these 1,023 tokens; got {got:.4f}"
    assert math.isfinite(ns["unigram_loss"]([0], 10, 5)), "a token never seen still gets probability 1 / (total + V), so the loss stays finite"

def check_bits_per_char(ns):
    chars = b["chars"] - len(b["first_tokens"][0])
    got = ns["bits_per_char"](b["trained"], b["predictions"], chars)
    want = b["trained"] * b["predictions"] / chars / math.log(2)
    assert abs(got - want) < 1e-9, f"GPT-2: {b['trained']} nats × {b['predictions']} predictions over {chars} characters = {want:.4f} bits per character; got {got}"
    assert abs(ns["bits_per_char"](2.0, 10, 20) - ns["bits_per_char"](1.0, 20, 20)) < 1e-12, "the same total surprise gives the same bits per character, however it was cut into tokens"
