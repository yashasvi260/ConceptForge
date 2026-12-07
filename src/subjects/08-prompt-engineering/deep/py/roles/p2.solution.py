import re

TURN = {
    "qwen2.5-coder:1.5b": r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>\n",
    "gemma4:12b": r"<\|turn>(\w+)\n(.*?)<turn\|>\n",
}

def parse_turns(text, model):
    """The messages a rendered prompt holds, read back as the model's template marks them.
    The open turn at the end (the generation prompt) is not a message; Gemma's "model" is the assistant."""
    turns = []
    for role, content in re.findall(TURN[model], text, flags=re.DOTALL):
        turns.append({"role": "assistant" if role == "model" else role, "content": content})
    return turns

text = "<|im_start|>system\nSort.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
print(parse_turns(text, "qwen2.5-coder:1.5b"))
