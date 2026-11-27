s = DATA["memory"]["static"]

def check_bytes(ns):
    assert ns["bytes_per_param"]("fp32") == 16, "fp32 Adam: 4 (weights) + 4 (gradients) + 8 (two Adam averages) = 16"
    assert ns["bytes_per_param"]("mixed") == 16, "mixed precision: 2 + 2 + 4 (master copy) + 4 + 4 = 16, no saving on these"

def check_gpt2_measured(ns):
    # Measured on GPT-2 small in fp32: weights, gradients and AdamW state, from the real tensors.
    measured = (s["weights_mb"] + s["grads_mb"] + s["adam_mb"]) * 1024 ** 2 / 1e9
    got = ns["training_gb"](s["params"], "fp32")
    assert abs(got - measured) < 0.01, f"GPT-2 small: {s['params']:,} × 16 bytes = {measured:.3f} GB measured; got {got:.3f}"

def check_llama(ns):
    got = ns["training_gb"](8.03e9, "mixed")
    assert abs(got - 128.48) < 0.01, f"Llama 3 8B: 8.03 billion × 16 bytes = 128.5 GB before a single activation; got {got:.2f}"
    assert abs(ns["inference_gb"](8.03e9) - 16.06) < 0.01, "but its 16-bit weights alone are 16.1 GB"
