"""Activation function layers."""

from __future__ import annotations

import numpy as np

from .base import Layer


class ReLU(Layer):
    """Rectified Linear Unit activation function."""

    def forward(self, input):
        """Apply ReLU: max(0, x)."""
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        """Compute the gradient: 1 where x > 0, else 0."""
        relu_grad = self.input > 0
        return grad_output * relu_grad


class Sigmoid(Layer):
    """Sigmoid activation function."""

    def forward(self, input):
        """Apply the sigmoid function."""
        self.output = 1 / (1 + np.exp(-input))
        return self.output

    def backward(self, grad_output):
        """Compute the gradient using sigmoid(x) * (1 - sigmoid(x))."""
        return grad_output * self.output * (1 - self.output)
