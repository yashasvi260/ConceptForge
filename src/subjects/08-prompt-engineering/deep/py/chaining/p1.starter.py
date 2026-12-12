import json, re

def fill(template, **values):
    """The template with each {slot} replaced by its value, in one pass: text put in is never filled again.
    Every slot needs a value and every value a slot."""
    # TODO: one pass over the template (re.sub), and a ValueError if the slots and the values differ
    for name, value in values.items():
        template = template.replace("{" + name + "}", str(value))
    return template

def step2_prompt(message, x):
    """Step 2's prompt: the message, and step 1's answer as read into values, written back as compact JSON."""
    # TODO: write the values back as JSON, without spaces: {"category":"card","amount":null,...}
    return fill(STEP2, ticket=message, json=str(x))

# Given: step 2's template, and lesson 5's reader (as written, without the ``` fence, else the last {...} block)
E = DATA["extraction"]
STEP2, TICKETS = E["task"]["chain"]["step2"], E["task"]["tickets"]
CATS, FIELDS = E["task"]["schema"]["properties"]["category"]["enum"], ["category", "amount", "currency", "urgent"]
def parse(out):
    s, depth = re.sub(r"^```(?:json)?\s*|\s*```$", "", out.strip()), 0
    for i in [None] + list(range(s.rfind("}"), -1, -1)):
        depth += {"}": 1, "{": -1}.get(s[i], 0) if i is not None else 0
        if i is None or (s[i] == "{" and depth == 0):
            try:
                return json.loads(s if i is None else s[i:s.rfind("}") + 1])
            except ValueError:
                if i is not None: return None
def read(out):
    x = parse(out)
    if not (isinstance(x, dict) and all(k in x for k in FIELDS) and x["category"] in CATS and isinstance(x["urgent"], bool)
            and (x["amount"] is None or type(x["amount"]) in (int, float)) and (x["currency"] is None or isinstance(x["currency"], str))):
        return None
    return (x["category"], x["amount"], x["currency"].upper() if x["currency"] else None, x["urgent"])

print(step2_prompt(TICKETS[2]["text"], read(E["runs"]["qwen2.5-coder:1.5b"]["r1f1c1s1"]["out"][8])))
