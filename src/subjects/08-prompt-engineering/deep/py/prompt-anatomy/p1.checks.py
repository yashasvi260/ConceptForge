QWEN = DATA["templates"]["models"]["qwen2.5-coder:1.5b"]["cases"]

def check_toy(ns):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}]
    got = ns["chatml"](msgs)
    want = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert got == want, f"each message as <|im_start|>role\\ncontent<|im_end|>\\n, then <|im_start|>assistant\\n: got {got!r}"
    got = ns["chatml"](msgs, add_generation_prompt=False)
    assert got == want[: -len("<|im_start|>assistant\n")], f"without the generation prompt the text ends after the last message: got {got!r}"

def check_default_system(ns):
    got = ns["chatml"]([{"role": "user", "content": "Hi"}])
    assert got.startswith("<|im_start|>system\nYou are Qwen"), f"no system message given: Qwen's default one comes first. Got {got[:60]!r}"

def check_recorded(ns):
    bad = [c["id"] for c in QWEN if ns["chatml"](c["messages"], c["options"]["add_generation_prompt"]) != c["text"]]
    assert not bad, f"these conversations differ from Qwen's official template: {bad}"
