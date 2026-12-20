"""
Rarity-based Weighted Accuracy (RWA) metric implementation.

The metric increases the contribution of correctly classified rare classes,
which makes it suitable for imbalanced and multiclass stream evaluation.

Exports:
    - calculate_rwa(y_true, y_pred, y_classes=None) -> float
"""

import numpy as np
from collections import Counter


def calculate_rwa(y_true, y_pred, y_classes=None):
    """
    Compute Rarity-based Weighted Accuracy (RWA).

    This version is multi-class safe.
    It assigns higher weight to correct classification of rarer classes.

    Parameters:
    - y_true: numpy array of true classes
    - y_pred: numpy array of predicted classes
    - y_classes: list/array of all classes to consider

    Returns:
    - float RWA score
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if len(y_true) == 0:
        return 0.0

    if y_classes is None:
        y_classes = np.unique(y_true)
    else:
        y_classes = np.asarray(y_classes, dtype=int)

    class_counts = Counter(y_true)

    # 1) per-class recall / accuracy
    per_class_accuracy = {}
    for c in y_classes:
        class_indices = np.where(y_true == c)[0]

        if len(class_indices) == 0:
            per_class_accuracy[int(c)] = 0.0
            continue

        correct_predictions = np.sum(y_pred[class_indices] == y_true[class_indices])
        per_class_accuracy[int(c)] = correct_predictions / len(class_indices)

    # 2) rarity weights
    total_samples = len(y_true)
    class_rarity_weights = {}

    sum_of_inverse_freq = 0.0
    for c in y_classes:
        count = class_counts.get(int(c), 0)
        if count > 0:
            sum_of_inverse_freq += total_samples / count

    if sum_of_inverse_freq == 0:
        return 0.0

    for c in y_classes:
        count = class_counts.get(int(c), 0)
        if count == 0:
            class_rarity_weights[int(c)] = 0.0
        else:
            frequency = count / total_samples
            class_rarity_weights[int(c)] = (1.0 / frequency) / sum_of_inverse_freq

    # 3) final RWA
    rwa_score = sum([
        class_rarity_weights[int(c)] * per_class_accuracy[int(c)]
        for c in y_classes
    ])

    return float(rwa_score)
