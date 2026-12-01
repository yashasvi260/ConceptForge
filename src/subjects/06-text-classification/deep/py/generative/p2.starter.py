LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def build_prompt(message, labels, descriptions):
    """A classification prompt with one lettered line per label, ending with 'Letter:' so the next token is the answer."""
    # TODO: the task, then "A. label: description" lines, then the message
    return message

print(build_prompt("Where is my card?", labels, [l["description"] for l in DATA["labels"]]))
