"""Tests for neural network layers."""

import numpy as np

from simple_nn_utseus.layers import Dense, Layer, ReLU, Sigmoid


class TestLayer:
    """Test the base Layer class."""

    def test_forward(self):
        """The base layer returns its input unchanged."""
        layer = Layer()
        x = np.array([[1, 2, 3]])
        output = layer.forward(x)
        np.testing.assert_array_equal(output, x)

    def test_backward(self):
        """The base layer returns the gradient unchanged."""
        layer = Layer()
        grad = np.array([[1, 2, 3]])
        output = layer.backward(grad)
        np.testing.assert_array_equal(output, grad)


class TestDense:
    """Test the Dense layer."""

    def test_initialization(self):
        layer = Dense(10, 5, learning_rate=0.01)
        assert layer.weights.shape == (10, 5)
        assert layer.biases.shape == (5,)
        assert layer.learning_rate == 0.01

    def test_forward_shape(self):
        layer = Dense(10, 5)
        x = np.random.randn(32, 10)
        output = layer.forward(x)
        assert output.shape == (32, 5)

    def test_backward_updates_weights(self):
        layer = Dense(10, 5, learning_rate=0.1)
        x = np.random.randn(32, 10)
        layer.forward(x)

        original_weights = layer.weights.copy()
        original_biases = layer.biases.copy()

        grad = np.random.randn(32, 5)
        grad_input = layer.backward(grad)

        assert grad_input.shape == (32, 10)
        assert not np.allclose(layer.weights, original_weights)
        assert not np.allclose(layer.biases, original_biases)

    def test_backward_requires_forward(self):
        layer = Dense(10, 5)
        with np.testing.assert_raises(RuntimeError):
            layer.backward(np.random.randn(2, 5))


class TestReLU:
    """Test the ReLU activation."""

    def test_forward_positive(self):
        layer = ReLU()
        x = np.array([[1, 2, 3]])
        np.testing.assert_array_equal(layer.forward(x), x)

    def test_forward_negative(self):
        layer = ReLU()
        x = np.array([[-1, -2, -3]])
        np.testing.assert_array_equal(layer.forward(x), np.zeros((1, 3)))

    def test_forward_mixed(self):
        layer = ReLU()
        x = np.array([[-1, 2, -3, 4]])
        expected = np.array([[0, 2, 0, 4]])
        np.testing.assert_array_equal(layer.forward(x), expected)

    def test_backward(self):
        layer = ReLU()
        x = np.array([[-1, 2, -3, 4]])
        layer.forward(x)

        grad = np.ones((1, 4))
        output_grad = layer.backward(grad)

        expected = np.array([[0, 1, 0, 1]])
        np.testing.assert_array_equal(output_grad, expected)


class TestSigmoid:
    """Test the Sigmoid activation."""

    def test_forward_and_backward(self):
        layer = Sigmoid()
        x = np.array([[0.0]])

        output = layer.forward(x)
        np.testing.assert_allclose(output, np.array([[0.5]]))

        grad_output = np.ones_like(x)
        np.testing.assert_allclose(layer.backward(grad_output), np.array([[0.25]]))
