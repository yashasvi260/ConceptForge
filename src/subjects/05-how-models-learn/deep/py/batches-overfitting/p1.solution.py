def effective_batch(per_device, accum_steps, devices):
    """Sequences per optimiser step: per-device batch × gradient-accumulation steps × number of devices."""
    return per_device * accum_steps * devices

def tokens_per_step(per_device, accum_steps, devices, seq_len):
    """Tokens seen by one optimiser step."""
    return effective_batch(per_device, accum_steps, devices) * seq_len

def epochs(steps, batch, seq_len, dataset_tokens):
    """How many times the run passes over the dataset."""
    return steps * batch * seq_len / dataset_tokens

print(effective_batch(4, 8, 2), tokens_per_step(4, 8, 2, 2048), epochs(1500, 32, 64, 620663))
