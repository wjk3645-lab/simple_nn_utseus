"""Internal preprocessing utilities (not part of the public API)."""

from __future__ import annotations

import numpy as np


def _normalize_images(images):
    """Normalize 0-255 pixel values to the [0, 1] range."""
    return images.astype(np.float32, copy=False) / np.float32(255.0)


def _create_validation_split(X, y, val_split: float = 0.1, seed: int = 42):
    """Split arrays into training and validation sets without a global RNG."""
    n_val = int(len(X) * val_split)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    val_indices = indices[:n_val]

    train_mask = np.ones(len(X), dtype=bool)
    train_mask[val_indices] = False

    return (
        X[train_mask],
        y[train_mask],
        X[val_indices],
        y[val_indices],
    )
