import numpy as np
ids = DATA["train"]["objective"]["ids"]    # the first sentence of Pride and Prejudice as GPT-2 token ids (26 of them)

def make_examples(ids):
    """Inputs and targets for next-token training: the same ids, shifted by one."""
    return list(ids[:-1]), list(ids[1:])

def batch_inputs_targets(batch):
    """For a (B, T) array of token ids: inputs and targets, both (B, T - 1)."""
    batch = np.asarray(batch)
    return batch[:, :-1], batch[:, 1:]

def predictions_per_step(batch_size, seq_len):
    """How many next-token predictions one training step scores."""
    return batch_size * (seq_len - 1)

x, y = make_examples(ids)
print(len(x), x[:3], y[:3], predictions_per_step(8, 1024))
