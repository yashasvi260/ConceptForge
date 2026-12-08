import re

OP = r"\s*[-+*/x×]\s*"
# numbers joined by operators, "=", a number; not inside a longer expression with words or units in it
EQ = re.compile(rf"(?<![\w.,$%*/+×=-])(?<![\d*/+x×-] )({NUM}(?:{OP}{NUM})+)\s*=\s*(-?{NUM})(?![\d,]|\.\d|{OP}[\d.$])")

def operand(s, pct):
    """value(s), except that with pct a trailing % means divide by 100."""
    return value(s) / 100 if pct and s.endswith("%") else value(s)

def calc(expr, pct):
    """Evaluate the left-hand side: x and × are multiplication."""
    python = re.sub(NUM, lambda m: repr(operand(m.group(), pct)), re.sub("[x×]", "*", expr))
    return eval(python)

def check_steps(text):
    """(equation, right?) for every step the pattern finds. Right under either reading of %."""
    found = []
    for m in EQ.finditer(text):
        ok = any(abs(calc(m.group(1), pct) - operand(m.group(2), pct)) < 1e-9 * max(1, abs(operand(m.group(2), pct)))
                 for pct in (True, False))
        found.append((m.group(0), ok))
    return found

print(check_steps("In three minutes, Joe throws 3 * 25 = 85 punches. 40% of $100,000 is 40%*$100,000 = $40,000"))
