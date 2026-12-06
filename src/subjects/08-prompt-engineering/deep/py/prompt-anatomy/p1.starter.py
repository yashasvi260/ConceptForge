DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def chatml(messages, add_generation_prompt=True):
    """Qwen2.5's chat template (ChatML): each message becomes <|im_start|>role, a newline, the content exactly as
    given, <|im_end|> and a newline. A conversation that doesn't open with a system message gets Qwen's default one
    first. The generation prompt opens the assistant's turn and stops there, so the model writes the rest."""
    # TODO: add the default system message if needed, wrap every message, then add the generation prompt
    return ""

print(chatml([{"role": "user", "content": "My card has not arrived."}]))
