import numpy as np

def confusion_matrix(y_true, y_pred, n):
    """Rows = true class, columns = predicted class. Predictions outside 0..n-1 (unparsable answers) are not counted."""
    cm = np.zeros((n, n), dtype=int)
    # TODO: add 1 to the right cell for every query
    return cm

print(confusion_matrix([0, 0, 1, 1], [0, 1, 1, -1], 2))
