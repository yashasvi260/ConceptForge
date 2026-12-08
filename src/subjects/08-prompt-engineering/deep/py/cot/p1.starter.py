def zero_shot(question):
    """Ask for the answer straight away, as Kojima et al.'s zero-shot baseline does."""
    # TODO: "Q: <question>", a newline, then "A: The answer (arabic numerals) is"
    return question

def zero_shot_cot(question):
    """The first of zero-shot CoT's two prompts: it asks for the reasoning only."""
    # TODO: "Q: <question>", a newline, then "A: Let's think step by step."
    return question

def answer_prompt(question, reasoning):
    """The second prompt: the first one, the reasoning the model wrote, then a cue for the answer alone."""
    # TODO: zero_shot_cot(question), a space, the reasoning without surrounding whitespace, a newline,
    # then "Therefore, the answer (arabic numerals) is"
    return reasoning

def few_shot(question, examples, cot=True):
    """Worked examples, then the question. With cot, each example shows its solution before "The answer is N."."""
    # TODO: one block per example: "Q: <question>", newline, "A: ", then (if cot) the solution and a newline,
    # then "The answer is <answer>."; blocks and the final "Q: <question>\nA:" separated by blank lines
    return question

q = DATA["gsm8k"]["test"][0]["question"]
print(few_shot(q, DATA["gsm8k"]["examples"][:2]))
