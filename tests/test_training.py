"""Tests for training utilities."""

import numpy as np

from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.training import forward, predict, train


class TestTraining:
    """Test training utilities."""

    def test_forward_pass(self):
        network = [Dense(10, 5), ReLU(), Dense(5, 3)]
        x = np.random.randn(32, 10)
        activations = forward(network, x)

        assert len(activations) == 3
        assert activations[-1].shape == (32, 3)

    def test_predict(self):
        network = [Dense(10, 5), ReLU(), Dense(5, 3)]
        x = np.random.randn(32, 10)
        predictions = predict(network, x)

        assert predictions.shape == (32,)
        assert predictions.dtype in (np.int32, np.int64)
        assert all(0 <= p < 3 for p in predictions)

    def test_train_reduces_loss(self):
        np.random.seed(42)
        network = [Dense(10, 10, learning_rate=0.1)]
        X = np.eye(10)
        y = np.arange(10)

        losses = [train(network, X, y) for _ in range(100)]

        assert losses[-1] < losses[0], "Loss should decrease during training"

    def test_train_requires_layers(self):
        with np.testing.assert_raises(ValueError):
            train([], np.eye(2), np.arange(2))
