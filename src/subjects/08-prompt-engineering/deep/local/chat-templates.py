# What a chat model actually reads: one conversation rendered by each model's own chat template, with its token count.
# Only the tokenizers are downloaded (a few MB), not the models.
from transformers import AutoTokenizer

conversation = [
    {"role": "system", "content": "You route bank messages."},
    {"role": "user", "content": "My card has not arrived."},
]
for repo in ["google/gemma-4-12B-it", "Qwen/Qwen2.5-Coder-1.5B-Instruct"]:
    tok = AutoTokenizer.from_pretrained(repo)
    for name, messages in [("system + user", conversation), ("user only", conversation[1:])]:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        print(f"{repo}, {name}: {n} tokens")
        print(f"  {text!r}")
