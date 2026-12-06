def gemma4(messages, add_generation_prompt=True, enable_thinking=False):
    """Gemma 4's chat template for text messages: <bos>, then each message as <|turn>role, a newline, the content with
    its surrounding whitespace removed, <turn|> and a newline; the assistant's role is called "model". With thinking
    on, the system turn starts with <|think|> and a newline (a system turn is opened for it if there's none). With
    thinking off, the generation prompt also writes an empty thought channel, <|channel>thought\\n<channel|>, so the
    model answers straight away."""
    # TODO: <bos>, the system turn (if any, or if thinking), every other message, then the generation prompt
    return ""

print(gemma4([{"role": "user", "content": "My card has not arrived."}]))
