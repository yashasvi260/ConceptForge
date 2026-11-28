def train_flops(n_params, n_tokens):
    """Training compute in FLOPs: about 6 per parameter per token (2 forward + 4 backward)."""
    return 6.0 * n_params * n_tokens

def tokens_per_param(n_params, n_tokens):
    """How many training tokens each parameter saw."""
    return n_tokens / n_params

def gpu_days(flops, n_gpus, flops_per_gpu):
    """Wall-clock days for `flops` on n_gpus, each sustaining flops_per_gpu per second."""
    return flops / (n_gpus * flops_per_gpu) / 86400

print(f"{train_flops(70e9, 1.4e12):.3g} FLOPs, {tokens_per_param(70e9, 1.4e12):.0f} tokens per parameter")
