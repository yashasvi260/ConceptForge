import re

def currencies(text):
    """The currency codes a text names, by code, symbol or word: "300 pounds" names GBP."""
    return {code for code, cue in CUES.items() if re.search(cue, text.lower())}

def check(message, x):
    """What is wrong with step 1's answer x (None if unreadable); empty means pass it on. If the message names a currency,
    the amount must be one of its numbers and the currency one it names; if it names none, both must be null."""
    if x is None:
        return ["unreadable"]
    named, found = currencies(message), []
    if (x[1] not in numbers(message)) if named else (x[1] is not None):
        found.append("amount not in the message")
    if (x[2] not in named) if named else (x[2] is not None):
        found.append("currency not in the message")
    return found

# Given: currency cues, and the numbers a text writes in digits or words ("two thousand five hundred" is 2500)
CUES = {"GBP": r"£|\bpounds?\b|\bgbp\b", "USD": r"\$|\bdollars?\b|\busd\b", "EUR": r"€|\beuros?\b|\beur\b", "INR": r"₹|\brupees?\b|\binr\b"}
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
WORDS |= {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
def numbers(text):
    found, total, cur, words = set(), 0, 0, False
    for tok in re.findall(r"\d[\d,]*(?:\.\d+)?|[a-z]+", text.lower()) + [""]:
        if tok in WORDS: cur, words = cur + WORDS[tok], True
        elif words and tok in ("hundred", "thousand"):
            total, cur = (total, cur * 100) if tok == "hundred" else (total + cur * 1000, 0)
        else:
            if words: found.add(total + cur)
            total, cur, words = 0, 0, False
            if tok[:1].isdigit(): found.add(float(tok.replace(",", "")))
    return found

print("qwen answers stopped:", sum(bool(check(TICKETS[i]["text"], read(r["out"][i * 4]))) for r in E["runs"]["qwen2.5-coder:1.5b"].values() for i in range(8)))
