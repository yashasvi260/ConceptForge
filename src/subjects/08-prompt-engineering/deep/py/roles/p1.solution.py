def build_messages(instructions, message, examples=(), layout="system", indicator="Category:"):
    """Chat messages for one classification request. examples are (message, answer) pairs.
    layout "user": one user message, examples inline; "system": instructions as the system message,
    each example as a user turn and an assistant turn, then the message as the last user turn."""
    ask = lambda m: f"Message: {m}\n{indicator}"
    if layout == "user":
        text = instructions
        if examples:
            text += "\n\nExamples:\n" + "\n".join(f"{ask(m)} {a}" for m, a in examples)
        return [{"role": "user", "content": f"{text}\n\n{ask(message)}"}]
    msgs = [{"role": "system", "content": instructions}]
    for m, a in examples:
        msgs += [{"role": "user", "content": ask(m)}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": ask(message)}]

for m in build_messages("Sort bank messages.", "My card is broken.", [("Where is my card?", "arrival")]):
    print(m)
