def early_stop(val_losses, patience):
    """Walk through validation losses in order. Stop once `patience` evaluations in a row have failed to beat the best.
    Return (index of the best evaluation, index where training stops)."""
    best, bad = 0, 0
    for i in range(1, len(val_losses)):
        if val_losses[i] < val_losses[best]:
            best, bad = i, 0
        else:
            bad += 1
            if bad >= patience:
                return best, i
    return best, len(val_losses) - 1

def generalisation_gap(train_loss, val_loss):
    """How much worse the model does on unseen text than on its training text."""
    return val_loss - train_loss

print(early_stop([3.0, 2.5, 2.2, 2.3, 2.4, 2.1, 2.6, 2.7], 2))
