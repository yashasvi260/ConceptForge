import re

NUM = r"\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?"

def value(s):
    """A number as written ("$1,200", ".75", "80%") as a float: no $, no thousands commas, % kept as a plain number."""
    return float(s.replace("$", "").replace(",", "").rstrip("%"))

def numbers(text):
    return [value(n) for n in re.findall("-?" + NUM, text)]

def first_number(text):
    found = numbers(text)
    return found[0] if found else None

def last_number(text):
    found = numbers(text)
    return found[-1] if found else None

def read_answer(text):
    """The number after "The answer is" if the text has one, otherwise the last number."""
    m = re.search(r"answer is\s*(-?" + NUM + ")", text, flags=re.I)
    return value(m.group(1)) if m else last_number(text)

p = DATA["gsm8k"]["test"][0]
print(p["solution"])
print(first_number(p["solution"]), last_number(p["solution"]), read_answer(p["solution"]), p["answer"])
