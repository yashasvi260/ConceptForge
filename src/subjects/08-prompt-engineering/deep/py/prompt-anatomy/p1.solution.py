DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def chatml(messages, add_generation_prompt=True):
    """Qwen2.5's chat template (ChatML): each message becomes <|im_start|>role, a newline, the content exactly as
    given, <|im_end|> and a newline. A conversation that doesn't open with a system message gets Qwen's default one
    first. The generation prompt opens the assistant's turn and stops there, so the model writes the rest."""
    if not messages or messages[0]["role"] != "system":
        messages = [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return text

print(chatml([{"role": "user", "content": "My card has not arrived."}]))
