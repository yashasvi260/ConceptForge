import re

NUM = r"\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?"   # $1,200  .75  3.5  80%

def value(s):
    """A number as written ("$1,200", ".75", "80%") as a float: no $, no thousands commas, % kept as a plain number."""
    # TODO: remove "$" and "," and a trailing "%", then float()
    return float(re.sub(r"[^\d.]", "", s) or 0)

def numbers(text):
    # TODO: every match of "-?" + NUM in the text, as values (a minus sign right before a number makes it negative)
    return []

def first_number(text):
    return None

def last_number(text):
    return None

def read_answer(text):
    """The number after "The answer is" if the text has one, otherwise the last number."""
    # TODO: re.search for "answer is" followed by optional spaces and a number (ignore case); else last_number
    return None

p = DATA["gsm8k"]["test"][0]
print(p["solution"])
print(first_number(p["solution"]), last_number(p["solution"]), read_answer(p["solution"]), p["answer"])
