import re

def parse_label(answer, labels, allow_none=False):
    """The category an answer names: the one mentioned first, ignoring case and writing "lost card" for "lost_card",
    as a whole word only. "none" counts only when the prompt allowed it. None when no category is named."""
    # TODO: search the lowercased answer for each label as a whole word (underscore or space between its words),
    # and return the label whose match starts first
    return answer.strip()

L = DATA["m06"]["labels"]
print(parse_label('The message falls under the category of "arrival."', L))
