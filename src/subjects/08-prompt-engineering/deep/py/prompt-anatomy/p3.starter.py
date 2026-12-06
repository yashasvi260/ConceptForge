def parts_of(content):
    """(part, start, end) character spans of a Module 06 prompt. Each blank-line separator belongs to the part it
    opens; the examples part exists only in the few-shot prompt; the output indicator starts at the last newline."""
    # TODO: find where "\n\nCategories:", "\n\nAnswer with", "\n\nExamples:" (maybe absent), the last
    # "\n\nMessage: " and the last "\n" start, and return the spans in order
    return []

def count_parts(content, content_start, offsets):
    """Tokens per part. A token belongs to the part holding its first character (offsets are (start, end) in the
    templated text, where the user's content begins at content_start); every other token is "template"."""
    # TODO: count each token in the part its start falls in, or in "template"
    return {}

s = DATA["samples"]["gemma4:12b"]["names"]
content = DATA["m06"]["prompts"]["names"].replace("{message}", DATA["m06"]["test"]["texts"][0])
print(count_parts(content, s["content_start"], s["offsets"]))
