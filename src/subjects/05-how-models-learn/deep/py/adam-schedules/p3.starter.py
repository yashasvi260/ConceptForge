import math

def lr_schedule(step, peak, warmup, total, final_frac=0.1):
    """Learning rate at a 0-based step: linear warm-up to peak over `warmup` steps ((step + 1) / warmup · peak),
    then cosine decay from peak down to final_frac · peak at step `total`."""
    # TODO
    return peak

print([round(lr_schedule(s, 3e-3, 100, 1500), 6) for s in (0, 49, 99, 100, 800, 1499)])
