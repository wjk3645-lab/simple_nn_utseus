"""Fully connected (Dense) layer implementation."""

from __future__ import annotations

import numpy as np

from .base import Layer
from ._utils import _he_initialization


class Dense(Layer):
    """Fully connected layer with learnable weights and biases."""

    def __init__(
        self,
        input_units: int,
        output_units: int,
        learning_rate: float = 0.1,
    ) -> None:
        """
        Initialize a Dense layer.

        Args:
            input_units: Number of input features.
            output_units: Number of output features.
            learning_rate: Learning rate for gradient descent.
        """
        if input_units <= 0 or output_units <= 0:
            raise ValueError("input_units and output_units must be positive.")

        self.learning_rate = learning_rate

        # He initialization works well with ReLU activations.
        self.weights = _he_initialization(input_units, output_units)
        self.biases = np.zeros(output_units, dtype=np.float64)
        self.input = None

    def forward(self, input):
        """Compute the forward pass: output = input @ weights + biases."""
        self.input = input
        return np.dot(input, self.weights) + self.biases

    def backward(self, grad_output):
        """
        Compute the backward pass and update parameters in place.

        Args:
            grad_output: Gradient of the loss with respect to the layer output.

        Returns:
            Gradient of the loss with respect to the layer input.
        """
        if self.input is None:
            raise RuntimeError("forward() must be called before backward().")

        grad_weights = np.dot(self.input.T, grad_output)
        grad_biases = np.sum(grad_output, axis=0)
        grad_input = np.dot(grad_output, self.weights.T)

        self.weights -= self.learning_rate * grad_weights
        self.biases -= self.learning_rate * grad_biases

        return grad_input
