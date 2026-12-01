import math

def wilson(correct, n, z=1.96):
    """95% Wilson score interval for an accuracy of correct / n."""
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half

def precision_at_rate(recall, false_positive_rate, base_rate):
    """Precision when a fraction base_rate of the traffic is really positive."""
    tp = recall * base_rate
    fp = false_positive_rate * (1 - base_rate)
    return tp / (tp + fp)

print(wilson(351, 400), precision_at_rate(0.8, 0.005, 0.01))
