def gemma4(messages, add_generation_prompt=True, enable_thinking=False):
    """Gemma 4's chat template for text messages: <bos>, then each message as <|turn>role, a newline, the content with
    its surrounding whitespace removed, <turn|> and a newline; the assistant's role is called "model". With thinking
    on, the system turn starts with <|think|> and a newline (a system turn is opened for it if there's none). With
    thinking off, the generation prompt also writes an empty thought channel, <|channel>thought\\n<channel|>, so the
    model answers straight away."""
    msgs = list(messages)
    text = "<bos>"
    if enable_thinking or (msgs and msgs[0]["role"] == "system"):
        system = msgs.pop(0)["content"].strip() if msgs and msgs[0]["role"] == "system" else ""
        text += "<|turn>system\n" + ("<|think|>\n" if enable_thinking else "") + system + "<turn|>\n"
    for m in msgs:
        role = "model" if m["role"] == "assistant" else m["role"]
        text += f"<|turn>{role}\n{m['content'].strip()}<turn|>\n"
    if add_generation_prompt:
        text += "<|turn>model\n" + ("" if enable_thinking else "<|channel>thought\n<channel|>")
    return text

print(gemma4([{"role": "user", "content": "My card has not arrived."}]))
