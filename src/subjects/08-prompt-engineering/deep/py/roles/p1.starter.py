def build_messages(instructions, message, examples=(), layout="system", indicator="Category:"):
    """Chat messages for one classification request. examples are (message, answer) pairs.
    layout "user": one user message, examples inline; "system": instructions as the system message,
    each example as a user turn and an assistant turn, then the message as the last user turn."""
    # TODO: each request reads "Message: <text>\n<indicator>"; an inline example adds " <answer>" after it.
    # "user": instructions, then (if any) a blank line, "Examples:" and one example per line pair,
    #         then a blank line and the request, all in one user message.
    # "system": a system message, then a user and an assistant message per example, then the request.
    return []

for m in build_messages("Sort bank messages.", "My card is broken.", [("Where is my card?", "arrival")]):
    print(m)
