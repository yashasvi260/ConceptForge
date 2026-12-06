def parts_of(content):
    """(part, start, end) character spans of a Module 06 prompt. Each blank-line separator belongs to the part it
    opens; the examples part exists only in the few-shot prompt; the output indicator starts at the last newline."""
    cat, ans = content.index("\n\nCategories:"), content.index("\n\nAnswer with")
    ex, msg, ind = content.find("\n\nExamples:"), content.rindex("\n\nMessage: "), content.rindex("\n")
    spans = [("instruction", 0, cat), ("categories", cat, ans)]
    spans += [("format", ans, ex), ("examples", ex, msg)] if ex >= 0 else [("format", ans, msg)]
    return spans + [("message", msg, ind), ("output indicator", ind, len(content))]

def count_parts(content, content_start, offsets):
    """Tokens per part. A token belongs to the part holding its first character (offsets are (start, end) in the
    templated text, where the user's content begins at content_start); every other token is "template"."""
    spans = parts_of(content)
    counts = {p: 0 for p, _, _ in spans}
    counts["template"] = 0
    for start, _ in offsets:
        i = start - content_start
        counts[next((p for p, a, b in spans if a <= i < b), "template")] += 1
    return counts

s = DATA["samples"]["gemma4:12b"]["names"]
content = DATA["m06"]["prompts"]["names"].replace("{message}", DATA["m06"]["test"]["texts"][0])
print(count_parts(content, s["content_start"], s["offsets"]))
