runs = DATA["runs"]["groups"]["overfit"]

def check_effective(ns):
    assert ns["effective_batch"](4, 8, 2) == 64, "4 per device × 8 accumulation steps × 2 devices = 64 sequences"
    assert ns["effective_batch"](1, 1, 1) == 1

def check_tokens(ns):
    assert ns["tokens_per_step"](4, 8, 2, 2048) == 131072, "64 sequences × 2,048 tokens = 131,072 tokens per step"
    # Llama 2: 4M-token batches of 4,096-token sequences = 1,024 sequences per step (e.g. 512 GPUs × 2).
    assert ns["tokens_per_step"](2, 1, 512, 4096) == 4194304, "512 devices × 2 sequences × 4,096 tokens = 4,194,304 (Llama 2's 4M)"

def check_epochs(ns):
    for r in runs:
        got = ns["epochs"](r["steps"], r["batch"], 64, r["train_chars"])
        assert abs(got - r["epochs"]) < 0.01, f"{r['name']}: {r['steps']} steps × {r['batch']} × 64 characters over {r['train_chars']:,} is {r['epochs']} epochs, got {got:.2f}"
