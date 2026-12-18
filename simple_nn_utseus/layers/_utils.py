"""Internal layer utilities (not part of the public API)."""

from __future__ import annotations

import numpy as np


def _he_initialization(input_size: int, output_size: int):
    """He initialization for weights used before ReLU activations."""
    return np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)


def _xavier_initialization(input_size: int, output_size: int):
    """Xavier initialization for weights."""
    return np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size)
