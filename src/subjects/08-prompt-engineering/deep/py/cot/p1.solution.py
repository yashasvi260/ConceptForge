def zero_shot(question):
    """Ask for the answer straight away, as Kojima et al.'s zero-shot baseline does."""
    return f"Q: {question}\nA: The answer (arabic numerals) is"

def zero_shot_cot(question):
    """The first of zero-shot CoT's two prompts: it asks for the reasoning only."""
    return f"Q: {question}\nA: Let's think step by step."

def answer_prompt(question, reasoning):
    """The second prompt: the first one, the reasoning the model wrote, then a cue for the answer alone."""
    return f"{zero_shot_cot(question)} {reasoning.strip()}\nTherefore, the answer (arabic numerals) is"

def few_shot(question, examples, cot=True):
    """Worked examples, then the question. With cot, each example shows its solution before "The answer is N."."""
    blocks = []
    for e in examples:
        steps = e["solution"] + "\n" if cot else ""
        blocks.append(f"Q: {e['question']}\nA: {steps}The answer is {e['answer']}.")
    return "\n\n".join(blocks + [f"Q: {question}\nA:"])

q = DATA["gsm8k"]["test"][0]["question"]
print(few_shot(q, DATA["gsm8k"]["examples"][:2]))
