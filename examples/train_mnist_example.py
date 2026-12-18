"""
Example: build and train a neural network on MNIST using simple_nn_utseus.

Run from the project root:

    python examples/train_mnist_example.py --epochs 10

The MNIST CSV files are read from the project root by default. Use
``--data-dir`` to point at another directory containing ``mnist_train.csv``
and ``mnist_test.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    print_network_architecture,
    set_random_seed,
    train_network,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root,
        help="Directory containing mnist_train.csv and mnist_test.csv.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of full-batch gradient-descent epochs (default: 50).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of the training set used for validation (default: 0.1).",
    )
    return parser.parse_args()


def main() -> None:
    """Load MNIST, build the network, and train it."""
    args = parse_args()
    if args.epochs <= 0:
        raise SystemExit("--epochs must be a positive integer.")

    set_random_seed(42)

    print(f"Loading MNIST data from {args.data_dir} ...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        args.data_dir / "mnist_train.csv",
        args.data_dir / "mnist_test.csv",
        val_split=args.val_split,
    )

    network = [
        Dense(784, 128, learning_rate=0.1),
        ReLU(),
        Dense(128, 64, learning_rate=0.1),
        ReLU(),
        Dense(64, 10, learning_rate=0.1),
    ]

    print_network_architecture(network)

    print("\nStarting training...")
    train_network(
        network=network,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_epochs=args.epochs,
    )

    print("\nTraining complete!")
    print(f"Test set shape: {X_test.shape}, labels: {y_test.shape}")


if __name__ == "__main__":
    main()
