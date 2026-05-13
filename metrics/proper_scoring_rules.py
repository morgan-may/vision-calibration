import numpy as np

def compute_brier_score(probabilities, labels):
    # If labels are 1D (indices), convert them to one-hot encoding
    if labels.ndim == 1:
        n_classes= probabilities.shape[1]
        labels = np.eye(n_classes)[labels]
    return (np.sum((probabilities - labels)**2, axis=1)).mean()