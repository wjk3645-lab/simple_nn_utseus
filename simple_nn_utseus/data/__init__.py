"""
Data loading and preprocessing utilities.

This subpackage provides functions for loading datasets such as MNIST.
"""

# Export public API
from .mnist_loader import load_mnist_from_csv

__all__ = [
    "load_mnist_from_csv",
]

# Note: _preprocessing is an internal module and is intentionally not exported.
