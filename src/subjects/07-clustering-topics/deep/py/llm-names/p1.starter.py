def name_prompt(templates, variant, keywords, docs):
    """The prompt sent to gemma4:12b: the variant's parts in order, joined by blank lines. The keywords part lists
    the words with ", "; the docs part puts each document on its own line after "- "."""
    # TODO: fill {keywords} and {docs}, then join the variant's parts with blank lines
    return ""

templates = {"intro": "Messages to a bank, grouped into one topic.", "keywords": "Keywords: {keywords}.",
             "docs": "Messages:\n{docs}", "ask": "Name the topic.",
             "variants": {"keywords": ["intro", "keywords", "ask"], "both": ["intro", "keywords", "docs", "ask"]}}
print(name_prompt(templates, "both", ["card", "arrive"], ["Where is my card?", "My card hasn't come"]))
