import numpy as np
from time import time

from calibration_toolbox import ECE, MCE, RMSCE, SCE, ACE, top_k_calibration_error, overconfidence_error
from classifier_calibration.calibration_error import classwise_ece
import calibration as cal

def skce_unbiased_linear(probs, labels, gamma=1.0):
    """
    Uses indexing to compute the residual dot products, making it memory-efficient.

    Time Complexity: O(N)
     Space Complexity: O(N)     

    The parameter \gamma determines the reach of the kernel. If it is too small, the kernel is too flat; if too large, it becomes too local (overfitting to specific probability values).
    - Median Heuristic: A common robust choice is the "Median Trick". Set \gamma =1/(median of squared distances between all pairs p_i,p_j). 
    This ensures the kernel varies most in the region where your data actually resides.
    - Cross-Validation: Since SKCE measures calibration, you can tune \gamma by finding the value that most consistently identifies 
    miscalibration on a held-out validation set.
    - Default Heuristic: For the RBF kernel in SVMs, a common default is 1/(number of features), which in this case would be 
    (1/(number of classes).
    """
    n = len(labels)
    m = n // 2
    
    # Slice into pairs
    p1 = probs[:2*m:2]
    p2 = probs[1:2*m:2]
    y1_idx = labels[:2*m:2]
    y2_idx = labels[1:2*m:2]
    
    # Kernel: exp(-gamma * ||p1 - p2||^2)
    dist_sq = np.sum((p1 - p2)**2, axis=1)
    k = np.exp(-gamma * dist_sq)
    
    # Optimized Dot Product: <y1-p1, y2-p2>
    # Expansion: y1·y2 - y1·p2 - y2·p1 + p1·p2
    # y1·y2 is 1 if labels match, 0 otherwise
    dot_y1_y2 = (y1_idx == y2_idx).astype(float)
    # y1·p2 is the value of p2 at index y1
    dot_y1_p2 = p2[np.arange(m), y1_idx]
    dot_y2_p1 = p1[np.arange(m), y2_idx]
    dot_p1_p2 = np.sum(p1 * p2, axis=1)
    
    res_dot = dot_y1_y2 - dot_y1_p2 - dot_y2_p1 + dot_p1_p2
    
    return np.mean(k * res_dot)

def skce_unbiased_quadratic(probs, labels, gamma=1.0):
    """
    Quadratic SKCE (Unbiased O(N^2))
    The quadratic version is more stable as it considers all pairs but is computationally expensive for large N. 
    """
    n = len(labels)
    # Compute all-pairs squared distances for the kernel
    sum_sq = np.sum(probs**2, axis=1)
    dist_sq = sum_sq[:, None] + sum_sq[None, :] - 2 * np.dot(probs, probs.T)
    # dist_sq[i, j] = ||p_i - p_j||^2
    K = np.exp(-gamma * dist_sq)
    
    # Compute all-pairs residual dot products
    y_match = (labels[:, None] == labels[None, :]).astype(float)
    dot_p = np.dot(probs, probs.T)
    res_dot = y_match - probs[:, labels].T - probs[:, labels] + dot_p
    
    # Remove diagonal (i=j) for unbiasedness
    mask = ~np.eye(n, dtype=bool)
    unbiased_sum = np.sum((K * res_dot)[mask])
    
    return unbiased_sum / (n * (n - 1))

def compute_calibration_metrics(probabilities, labels, metrics_to_compute=None, k=2, n_bins=15, n_bins_classwise_ece=100, gamma_skce_unbiased_linear=1.0, gamma_skce_unbiased_quadratic=1.0):
    """
    Computes various calibration error metrics based on predicted probabilities and ground truth labels.
    No need to define the DataFrame columns ahead of time; it adapts to whatever dict_metrics contains on the first epoch.

    Args:
        probabilities (numpy.ndarray): Predicted class probabilities of shape (N, C).
        labels (numpy.ndarray): Ground truth labels of shape (N,).
        metrics_to_compute (list[str]): List of metric names to calculate.
        k (int): Parameter for top_k_calibration_error. Defaults to 2.
        n_bins (int): Number of bins for standard metrics (ECE, MCE, etc.). Defaults to 15.
        n_bins_classwise_ece (int): Number of bins for classwise_ECE. Defaults to 100.

    Returns:
        dict: A dictionary where keys are metric names and values are the calculated results.
    """
    if metrics_to_compute is None:
        return {}

    metrics_dict = {}

    # Define a mapping of metric names to their respective functions and arguments
    metric_map = {
        "ECE": lambda: ECE(probabilities, labels, n_bins),
        "MCE": lambda: MCE(probabilities, labels, n_bins),
        "RMSCE": lambda: RMSCE(probabilities, labels, n_bins),
        "SCE": lambda: SCE(probabilities, labels, n_bins),
        "ACE": lambda: ACE(probabilities, labels, n_bins),
        "top_k_calibration_error": lambda: top_k_calibration_error(probabilities, labels, k=k),
        "overconfidence_error": lambda: overconfidence_error(probabilities, labels),
        "classwise-ECE": None,        # Handled separately due to unique import
        "ECE stable-binning": None,   # Handled separately due to unique import
        "SKCE unbiased-linear": None,  # Handled separately due to unique implementation (defined in a separate function)
        "SKCE unbiased-quadratic": None  # Handled separately due to unique implementation (defined in a separate function)
    }

    for metric in metrics_to_compute:
        if metric not in metric_map:
            continue
            
        # start_time = time()#time.time()
        
        # Handle standard metrics via the map
        if metric_map[metric] is not None:
            metrics_dict[metric] = metric_map[metric]()
        
        # Handle specialized metrics with unique imports/definitions
        elif metric == "classwise-ECE":
            probabilities = np.asarray(probabilities)
            labels = np.asarray(labels)
            val = classwise_ece(num_bins=100, pred_probs=probabilities, labels=labels)
            metrics_dict[metric] = val
            
        elif metric == "ECE stable-binning":
            metrics_dict[metric] = cal.get_top_calibration_error(probabilities, labels, p=1)

        elif metric == "SKCE unbiased-linear":
            metrics_dict[metric] = skce_unbiased_linear(probabilities, labels, gamma=gamma_skce_unbiased_linear)

        elif metric == "SKCE unbiased-quadratic":
            metrics_dict[metric] = skce_unbiased_quadratic(probabilities, labels, gamma=gamma_skce_unbiased_quadratic)

        # elapsed = time() - start_time
        # print(f'{metric} computed in: {elapsed:.4f}s')

    return metrics_dict

def calculate_ece(probs, labels, n_bins=15):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = ((probs.max(axis=1) > bin_lower) & (probs.max(axis=1) <= bin_upper))
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(probs[in_bin].argmax(axis=1) == labels[in_bin])
            avg_confidence_in_bin = np.mean(probs[in_bin].max(axis=1))
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece