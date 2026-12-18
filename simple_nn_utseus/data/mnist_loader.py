"""MNIST data loading utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._preprocessing import _create_validation_split, _normalize_images


def _read_mnist_csv(csv_path):
    """Read an MNIST CSV file with or without a header row."""
    preview = pd.read_csv(csv_path, header=None, nrows=1)
    if preview.empty:
        raise ValueError(f"CSV file is empty: {csv_path}")

    first_cell = preview.iloc[0, 0]
    try:
        float(first_cell)
    except (TypeError, ValueError):
        # The first cell is text such as "label", so the file has a header.
        header = 0
    else:
        # The first cell is a numeric label, so the file has no header.
        header = None

    return pd.read_csv(csv_path, header=header)


def load_mnist_from_csv(
    train_csv_path,
    test_csv_path,
    val_split: float = 0.1,
    seed: int = 42,
):
    """
    Load the MNIST dataset from CSV files and split it into train/val/test sets.

    The CSV files are expected to contain the label in the first column and
    784 pixel values (0-255) in the remaining columns.  Images are normalized
    to the [0, 1] range.

    Args:
        train_csv_path: Path to the training CSV file.
        test_csv_path: Path to the test CSV file.
        val_split: Fraction of the training data to hold out for validation.
        seed: Random seed used to create the validation split.

    Returns:
        Tuple of ``(X_train, y_train, X_val, y_val, X_test, y_test)``.
    """
    if not 0.0 <= val_split < 1.0:
        raise ValueError("val_split must be in the range [0, 1).")

    train_data = _read_mnist_csv(train_csv_path)
    test_data = _read_mnist_csv(test_csv_path)

    y_train_full = train_data.iloc[:, 0].to_numpy(np.int64)
    X_train_full = _normalize_images(train_data.iloc[:, 1:].to_numpy())

    y_test = test_data.iloc[:, 0].to_numpy(np.int64)
    X_test = _normalize_images(test_data.iloc[:, 1:].to_numpy())

    if X_train_full.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Training and test data must have the same number of features, "
            f"got {X_train_full.shape[1]} and {X_test.shape[1]}."
        )

    X_train, y_train, X_val, y_val = _create_validation_split(
        X_train_full, y_train_full, val_split=val_split, seed=seed
    )

    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"Test data shape: {X_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test
