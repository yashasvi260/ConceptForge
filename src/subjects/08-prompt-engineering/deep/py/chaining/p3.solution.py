import re

def reply_check(reply, message, x):
    """What is wrong with step 2's reply to a message, given step 1's values x. It must repeat the amount (if there
    is one), add no number the message doesn't have, and be two sentences long."""
    found, said = [], numbers(reply)
    if x[1] is not None and x[1] not in said:
        found.append("amount missing")
    if said - numbers(message):
        found.append("a number not in the message")
    if len([s for s in re.split(r"(?<=[.!?])\s+", reply.strip()) if s]) != 2:
        found.append("not two sentences")
    return found

def run(message, step1, step2):
    """The chain with checks: step1 turns a message into an answer, step2 a prompt into a reply.
    Returns ("sent", reply) or ("to a person", what is wrong); step 2 runs only on an answer that passes."""
    x = read(step1(message))
    problems = check(message, x)
    if problems:
        return "to a person", problems
    reply = step2(step2_prompt(message, x))
    problems = reply_check(reply, message, x)
    return ("to a person", problems) if problems else ("sent", reply)

# Given: the recordings as stand-ins for the model. gemma4:12b did both steps; qwen2.5-coder:1.5b only answered step 1.
C, G, Q = E["chain"], E["runs"]["gemma4:12b"]["r1f1c0s1"]["out"], E["runs"]["qwen2.5-coder:1.5b"]["r1f1c0s1"]["out"]
def recorded(runs):
    return lambda message: runs[[t["text"] for t in TICKETS].index(message) * 4]
def gemma_step2(prompt):
    return C["replies"][C["prompts"].index(prompt)] if prompt in C["prompts"] else "(not recorded)"

for t in TICKETS:   # gemma's whole chain; would qwen's step 1 answer reach step 2?
    print(t["id"], run(t["text"], recorded(G), gemma_step2)[0], "| qwen:", check(t["text"], read(recorded(Q)(t["text"]))) or "on to step 2")
