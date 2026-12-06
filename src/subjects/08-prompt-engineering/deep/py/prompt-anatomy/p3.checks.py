M = DATA["m06"]

def check_toy(ns):
    c = "Do it.\n\nCategories:\n- a\n\nAnswer with a.\n\nMessage: hi\nCategory:"
    spans = ns["parts_of"](c)
    assert [p for p, _, _ in spans] == ["instruction", "categories", "format", "message", "output indicator"], f"parts in order, no examples part here: got {spans}"
    assert "".join(c[a:b] for _, a, b in spans) == c, "the spans must cover the prompt exactly, without gaps or overlaps"
    assert c[spans[1][1]:spans[1][2]].startswith("\n\nCategories:"), "a separator belongs to the part it opens"
    # tokens at 0-3 are template; the content starts at 3
    got = ns["count_parts"](c, 3, [(0, 3), (3, 5), (5, 9), (9, 11), (len(c) + 3, len(c) + 5)])
    assert got["template"] == 2 and got["instruction"] == 2 and got["categories"] == 1, f"a token counts in the part of its first character: got {got}"

def check_recorded(ns):
    bad = []
    for model, kinds in DATA["samples"].items():
        for kind, s in kinds.items():
            a = DATA["anatomy"][model][kind]
            want = a["rows_if_varying"][0] if a["rows_if_varying"] else dict(a["fixed"], message=a["message"][0])
            content = M["prompts"][kind].replace("{message}", M["test"]["texts"][0])
            if ns["count_parts"](content, s["content_start"], s["offsets"]) != want:
                bad.append(f"{model} {kind}")
    assert not bad, f"counts differ from the recorded ones for: {bad}"
