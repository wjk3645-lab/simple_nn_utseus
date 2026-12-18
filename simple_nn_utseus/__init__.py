"""
Simple Neural Network Package (simple_nn_utseus)

A small, educational neural network library implemented from scratch with NumPy.

Main components:
    - data: loading and preprocessing utilities
    - layers: neural network layer implementations
    - losses: loss functions and their gradients
    - training: forward/backward helpers and the training loop
    - utils: general helper functions

Example:
    >>> from simple_nn_utseus import Dense, ReLU, train_network
    >>> network = [Dense(784, 64), ReLU(), Dense(64, 10)]
    >>> train_network(network, X_train, y_train, X_val, y_val, num_epochs=10)
"""

__version__ = "0.1.0"
__author__ = "UTSEUS Data Engineering"

# Import from subpackages and expose the most commonly used items at the top
# level.  The subpackages still control their own public API through __all__.
from .data import load_mnist_from_csv
from .layers import Layer, Dense, ReLU, Sigmoid
from .losses import softmax_crossentropy_with_logits, softmax
from .training import forward, predict, train, train_network
from .utils import set_random_seed, print_network_architecture

__all__ = [
    # Data utilities
    "load_mnist_from_csv",
    # Layers
    "Layer",
    "Dense",
    "ReLU",
    "Sigmoid",
    # Losses
    "softmax_crossentropy_with_logits",
    "softmax",
    # Training
    "forward",
    "predict",
    "train",
    "train_network",
    # Utils
    "set_random_seed",
    "print_network_architecture",
]
