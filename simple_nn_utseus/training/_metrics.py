"""Internal metrics computation (not part of the public API)."""

from __future__ import annotations

import numpy as np


def _compute_accuracy(predictions, labels):
    """Compute classification accuracy."""
    return float(np.mean(predictions == labels))


def _compute_confusion_matrix(predictions, labels, num_classes: int):
    """Compute a confusion matrix."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(labels, predictions):
        matrix[true, pred] += 1
    return matrix
