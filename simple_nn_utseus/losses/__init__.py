"""
Loss functions for neural network training.

This subpackage provides loss functions and their gradients.
"""

from .crossentropy import softmax_crossentropy_with_logits, softmax

__all__ = [
    "softmax_crossentropy_with_logits",
    "softmax",
]
