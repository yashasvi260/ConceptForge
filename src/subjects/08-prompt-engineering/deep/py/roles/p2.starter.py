import re

TURN = {
    # TODO: one regular expression per template, capturing the role and the content of one closed turn.
    # Qwen: <|im_start|>role, a newline, the content, <|im_end|>, a newline. Gemma: <|turn> and <turn|>.
    "qwen2.5-coder:1.5b": r"",
    "gemma4:12b": r"",
}

def parse_turns(text, model):
    """The messages a rendered prompt holds, read back as the model's template marks them.
    The open turn at the end (the generation prompt) is not a message; Gemma's "model" is the assistant."""
    # TODO: re.findall with re.DOTALL (content can span lines); keep content as it is; rename "model".
    return []

text = "<|im_start|>system\nSort.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
print(parse_turns(text, "qwen2.5-coder:1.5b"))
