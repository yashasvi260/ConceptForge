# Bytes per parameter for training with Adam. "fp32": 32-bit weights and gradients, plus Adam's two averages.
# "mixed": 16-bit weights and gradients for the maths, a 32-bit master copy of the weights, and Adam's averages in 32 bits.
def bytes_per_param(mode):
    """Bytes per parameter for weights + gradients + optimiser state (activations not included)."""
    # TODO
    return 0

def training_gb(n_params, mode):
    """Memory for weights, gradients and Adam state, in GB (10⁹ bytes)."""
    # TODO
    return 0.0

def inference_gb(n_params, bytes_per_weight=2):
    """Just the weights, as for generation in 16-bit."""
    # TODO
    return 0.0

print(bytes_per_param("fp32"), bytes_per_param("mixed"), training_gb(8.03e9, "mixed"), inference_gb(8.03e9))
