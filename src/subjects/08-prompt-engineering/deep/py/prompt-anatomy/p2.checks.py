GEMMA = DATA["templates"]["models"]["gemma4:12b"]["cases"]

def check_toy(ns):
    got = ns["gemma4"]([{"role": "user", "content": " Hi "}, {"role": "assistant", "content": "Yo"}], add_generation_prompt=False)
    want = "<bos><|turn>user\nHi<turn|>\n<|turn>model\nYo<turn|>\n"
    assert got == want, f"<bos>, then <|turn>role\\ncontent<turn|>\\n with the content stripped and assistant called model: got {got!r}"

def check_generation_prompt(ns):
    msgs = [{"role": "user", "content": "Hi"}]
    off, on = ns["gemma4"](msgs), ns["gemma4"](msgs, enable_thinking=True)
    assert off.endswith("<|turn>model\n<|channel>thought\n<channel|>"), f"thinking off: an empty thought channel follows the model turn. Got the end {off[-40:]!r}"
    assert on.endswith("<|turn>model\n") and "<|turn>system\n<|think|>\n<turn|>\n" in on, f"thinking on: <|think|> opens a system turn and the model turn is left open. Got {on!r}"

def check_recorded(ns):
    bad = [c["id"] for c in GEMMA if ns["gemma4"](c["messages"], c["options"]["add_generation_prompt"], c["options"].get("enable_thinking", False)) != c["text"]]
    assert not bad, f"these conversations differ from Gemma 4's official template: {bad}"
