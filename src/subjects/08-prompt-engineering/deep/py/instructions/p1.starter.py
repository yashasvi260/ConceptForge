HEAD = "You route messages from a bank's customers. Choose exactly one category for the message.\n\nCategories:\n"
GUARD = "\n\nIf the message fits none of the categories, answer none."
ANSWER = "\n\nAnswer with the category name only."

def build_prompt(message, labels, descriptions=None, order=None, message_first=False, guard=False):
    """Module 06's classification prompt. labels[i] is described by descriptions[i] (None: names only); order lists
    label indices in the order to show them; message_first moves "Message: ..." to the top; guard allows "none"."""
    # TODO: one line per label, "- name" or "- name: description", in the given order (default: as listed);
    # then the guard (if asked) and the answer format; then the message and "Category:" (or the message first)
    return ""

I = DATA["instructions"]
print(build_prompt("My card is broken.", DATA["m06"]["labels"], order=I["orders"]["reversed"]))
