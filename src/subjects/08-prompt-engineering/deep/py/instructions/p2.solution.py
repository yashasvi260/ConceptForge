import re

def parse_label(answer, labels, allow_none=False):
    """The category an answer names: the one mentioned first, ignoring case and writing "lost card" for "lost_card",
    as a whole word only. "none" counts only when the prompt allowed it. None when no category is named."""
    text = answer.lower()
    found = []
    for label in labels + (["none"] if allow_none else []):
        pattern = r"(?<![a-z_])" + label.replace("_", "[_ ]") + r"(?![a-z_])"
        m = re.search(pattern, text)
        if m:
            found.append((m.start(), label))
    return min(found)[1] if found else None

L = DATA["m06"]["labels"]
print(parse_label('The message falls under the category of "arrival."', L))
