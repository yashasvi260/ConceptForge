import re

OP = r"\s*[-+*/x×]\s*"
# numbers joined by operators, "=", a number; not inside a longer expression with words or units in it
EQ = re.compile(rf"(?<![\w.,$%*/+×=-])(?<![\d*/+x×-] )({NUM}(?:{OP}{NUM})+)\s*=\s*(-?{NUM})(?![\d,]|\.\d|{OP}[\d.$])")

def operand(s, pct):
    """value(s), except that with pct a trailing % means divide by 100."""
    return value(s)

def calc(expr, pct):
    """Evaluate the left-hand side: x and × are multiplication."""
    # TODO: replace x and × by *, replace each NUM match by repr(operand(match, pct)), then eval
    return 0

def check_steps(text):
    """(equation, right?) for every step the pattern finds. Right under either reading of %."""
    # TODO: for each m in EQ.finditer(text): m.group(1) is the left side, m.group(2) the claimed result;
    # right if calc(left, pct) equals operand(result, pct) for pct True or False (allow a tiny relative error)
    return []

print(check_steps("In three minutes, Joe throws 3 * 25 = 85 punches. 40% of $100,000 is 40%*$100,000 = $40,000"))
