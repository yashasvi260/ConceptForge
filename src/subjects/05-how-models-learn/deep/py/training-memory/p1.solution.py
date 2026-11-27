# Bytes per parameter for training with Adam. "fp32": 32-bit weights and gradients, plus Adam's two averages.
# "mixed": 16-bit weights and gradients for the maths, a 32-bit master copy of the weights, and Adam's averages in 32 bits.
def bytes_per_param(mode):
    """Bytes per parameter for weights + gradients + optimiser state (activations not included)."""
    if mode == "fp32":
        return 4 + 4 + 4 + 4            # weights, gradients, Adam m, Adam v
    if mode == "mixed":
        return 2 + 2 + 4 + 4 + 4        # 16-bit weights, 16-bit gradients, 32-bit master weights, m, v
    raise ValueError(mode)

def training_gb(n_params, mode):
    """Memory for weights, gradients and Adam state, in GB (10⁹ bytes)."""
    return n_params * bytes_per_param(mode) / 1e9

def inference_gb(n_params, bytes_per_weight=2):
    """Just the weights, as for generation in 16-bit."""
    return n_params * bytes_per_weight / 1e9

print(bytes_per_param("fp32"), bytes_per_param("mixed"), training_gb(8.03e9, "mixed"), inference_gb(8.03e9))
