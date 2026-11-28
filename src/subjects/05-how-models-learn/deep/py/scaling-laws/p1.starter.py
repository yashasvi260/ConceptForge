def train_flops(n_params, n_tokens):
    """Training compute in FLOPs: about 6 per parameter per token (2 forward + 4 backward)."""
    # TODO
    return 0.0

def tokens_per_param(n_params, n_tokens):
    """How many training tokens each parameter saw."""
    # TODO
    return 0.0

def gpu_days(flops, n_gpus, flops_per_gpu):
    """Wall-clock days for `flops` on n_gpus, each sustaining flops_per_gpu per second."""
    # TODO: seconds = flops / (n_gpus * flops_per_gpu); a day is 86,400 s
    return 0.0

print(f"{train_flops(70e9, 1.4e12):.3g} FLOPs, {tokens_per_param(70e9, 1.4e12):.0f} tokens per parameter")
