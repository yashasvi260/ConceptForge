import numpy as np
ids = DATA["train"]["objective"]["ids"]    # the first sentence of Pride and Prejudice as GPT-2 token ids (26 of them)

def make_examples(ids):
    """Inputs and targets for next-token training: the same ids, shifted by one."""
    # TODO
    return list(ids), list(ids)

def batch_inputs_targets(batch):
    """For a (B, T) array of token ids: inputs and targets, both (B, T - 1)."""
    batch = np.asarray(batch)
    # TODO
    return batch, batch

def predictions_per_step(batch_size, seq_len):
    """How many next-token predictions one training step scores."""
    # TODO
    return 0

x, y = make_examples(ids)
print(len(x), x[:3], y[:3], predictions_per_step(8, 1024))
