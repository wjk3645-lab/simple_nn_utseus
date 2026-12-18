"""Tests for data loading."""

import os
import tempfile

import numpy as np
import pandas as pd

from simple_nn_utseus.data import load_mnist_from_csv


class TestDataLoading:
    """Test data loading functions."""

    def test_load_mnist_from_csv(self):
        """Load synthetic MNIST CSVs and check shapes and value ranges."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = os.path.join(tmpdir, "train.csv")
            test_path = os.path.join(tmpdir, "test.csv")

            rng = np.random.default_rng(0)
            train_data = rng.integers(0, 255, (100, 785))
            train_data[:, 0] = rng.integers(0, 10, 100)
            pd.DataFrame(train_data).to_csv(train_path, index=False, header=False)

            test_data = rng.integers(0, 255, (20, 785))
            test_data[:, 0] = rng.integers(0, 10, 20)
            pd.DataFrame(test_data).to_csv(test_path, index=False, header=False)

            X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
                train_path, test_path, val_split=0.2
            )

            assert X_train.shape == (80, 784)
            assert X_val.shape == (20, 784)
            assert X_test.shape == (20, 784)
            assert y_train.shape == (80,)
            assert y_val.shape == (20,)
            assert y_test.shape == (20,)

            assert X_train.min() >= 0
            assert X_train.max() <= 1
            assert X_test.min() >= 0
            assert X_test.max() <= 1

            assert y_train.min() >= 0
            assert y_train.max() <= 9

    def test_validation_split_is_reproducible(self):
        """The same seed produces the same validation split."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = os.path.join(tmpdir, "train.csv")
            test_path = os.path.join(tmpdir, "test.csv")

            rng = np.random.default_rng(1)
            train_data = rng.integers(1, 100, (50, 785))
            train_data[:, 0] = rng.integers(0, 10, 50)
            pd.DataFrame(train_data).to_csv(train_path, index=False, header=False)

            test_data = rng.integers(1, 100, (10, 785))
            test_data[:, 0] = rng.integers(0, 10, 10)
            pd.DataFrame(test_data).to_csv(test_path, index=False, header=False)

            first = load_mnist_from_csv(train_path, test_path, val_split=0.2, seed=7)
            second = load_mnist_from_csv(train_path, test_path, val_split=0.2, seed=7)

            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)

    def test_rejects_invalid_val_split(self):
        with np.testing.assert_raises(ValueError):
            load_mnist_from_csv("unused.csv", "unused.csv", val_split=1.0)
