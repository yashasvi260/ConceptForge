LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def build_prompt(message, labels, descriptions):
    """A classification prompt with one lettered line per label, ending with 'Letter:' so the next token is the answer."""
    lines = [f"{LETTERS[i]}. {l}: {d}" for i, (l, d) in enumerate(zip(labels, descriptions))]
    return (
        "You route messages from a bank's customers. Choose exactly one category for the message.\n\nCategories:\n"
        + "\n".join(lines)
        + f"\n\nAnswer with the category's letter only.\n\nMessage: {message}\nLetter:"
    )

print(build_prompt("Where is my card?", labels, [l["description"] for l in DATA["labels"]]))
