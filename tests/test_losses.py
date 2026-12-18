"""Tests for loss functions."""

import numpy as np

from simple_nn_utseus.losses import softmax, softmax_crossentropy_with_logits


class TestLosses:
    """Test the softmax and cross-entropy helpers."""

    def test_softmax_sums_to_one(self):
        logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        probs = softmax(logits)
        np.testing.assert_allclose(probs.sum(axis=1), np.array([1.0, 1.0]))
        assert np.all(probs >= 0)

    def test_softmax_is_numerically_stable(self):
        logits = np.array([[1000.0, 1001.0, 1002.0]])
        probs = softmax(logits)
        assert np.all(np.isfinite(probs))
        np.testing.assert_allclose(probs.sum(), 1.0)

    def test_crossentropy_and_gradient(self):
        logits = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        labels = np.array([0, 2])

        loss, grad = softmax_crossentropy_with_logits(logits, labels)

        assert np.isscalar(loss)
        assert loss > 0
        assert grad.shape == logits.shape
        np.testing.assert_allclose(grad.sum(axis=1), np.zeros(2), atol=1e-12)

    def test_correct_prediction_has_lower_loss(self):
        logits = np.array([[2.0, 0.0, 0.0]])
        low_loss, _ = softmax_crossentropy_with_logits(logits, np.array([0]))
        high_loss, _ = softmax_crossentropy_with_logits(logits, np.array([2]))
        assert low_loss < high_loss
