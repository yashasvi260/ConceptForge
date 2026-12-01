import math

def wilson(correct, n, z=1.96):
    """95% Wilson score interval for an accuracy of correct / n."""
    # TODO
    return 0.0, 1.0

def precision_at_rate(recall, false_positive_rate, base_rate):
    """Precision when a fraction base_rate of the traffic is really positive."""
    # TODO: of all traffic, what fraction is a true positive, and what fraction a false positive?
    return 0.0

print(wilson(351, 400), precision_at_rate(0.8, 0.005, 0.01))
