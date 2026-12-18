"""Training utilities for neural networks."""

from __future__ import annotations

import numpy as np

from ..losses.crossentropy import softmax_crossentropy_with_logits, softmax
from ._metrics import _compute_accuracy


def forward(network, X):
    """
    Perform a forward pass through the network.

    Args:
        network: Sequence of layer objects.
        X: Input data.

    Returns:
        List of activations from each layer.
    """
    activations = []
    input_data = X

    for layer in network:
        input_data = layer.forward(input_data)
        activations.append(input_data)

    return activations


def predict(network, X):
    """
    Get class predictions from the network.

    Args:
        network: Sequence of layer objects.
        X: Input data.

    Returns:
        Predicted class labels.
    """
    logits = forward(network, X)[-1]
    probs = softmax(logits)
    return np.argmax(probs, axis=-1)


def train(network, X, y):
    """
    Train the network on a batch of data using one gradient-descent step.

    Args:
        network: Sequence of layer objects.
        X: Input data.
        y: True labels.

    Returns:
        Loss value before the parameter update.
    """
    if not network:
        raise ValueError("network must contain at least one layer.")

    activations = forward(network, X)
    logits = activations[-1]

    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    grad_output = grad_logits
    for layer in reversed(network):
        grad_output = layer.backward(grad_output)

    return loss


def train_network(
    network,
    X_train,
    y_train,
    X_val,
    y_val,
    num_epochs: int = 200,
):
    """
    Run the full-batch gradient-descent training loop.

    Args:
        network: Sequence of layer objects.
        X_train: Training data.
        y_train: Training labels.
        X_val: Validation data.
        y_val: Validation labels.
        num_epochs: Number of training epochs.
    """
    if not network:
        raise ValueError("network must contain at least one layer.")

    print(f"Training on {len(X_train)} examples using Gradient Descent")

    for epoch in range(num_epochs):
        loss = train(network, X_train, y_train)

        train_predictions = predict(network, X_train)
        train_accuracy = _compute_accuracy(train_predictions, y_train)

        val_predictions = predict(network, X_val)
        val_accuracy = _compute_accuracy(val_predictions, y_val)

        print(
            f"Epoch {epoch + 1}/{num_epochs} - "
            f"Loss: {loss:.4f}, "
            f"Train Acc: {train_accuracy:.4f}, "
            f"Val Acc: {val_accuracy:.4f}"
        )
