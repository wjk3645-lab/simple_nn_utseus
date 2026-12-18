"""Tests for the package's public API and import hierarchy."""

import simple_nn_utseus
from simple_nn_utseus import data, layers, losses, training, utils
from simple_nn_utseus.data import load_mnist_from_csv
from simple_nn_utseus.layers import Dense, Layer, ReLU, Sigmoid
from simple_nn_utseus.losses import softmax, softmax_crossentropy_with_logits
from simple_nn_utseus.training import forward, predict, train, train_network
from simple_nn_utseus.utils import print_network_architecture, set_random_seed


def test_version():
    assert simple_nn_utseus.__version__ == "0.1.0"


def test_top_level_exports_are_available():
    for name in (
        "load_mnist_from_csv",
        "Layer",
        "Dense",
        "ReLU",
        "Sigmoid",
        "softmax_crossentropy_with_logits",
        "softmax",
        "forward",
        "predict",
        "train",
        "train_network",
        "set_random_seed",
        "print_network_architecture",
    ):
        assert name in simple_nn_utseus.__all__
        assert hasattr(simple_nn_utseus, name)


def test_subpackage_all_values():
    assert data.__all__ == ["load_mnist_from_csv"]
    assert layers.__all__ == ["Layer", "Dense", "ReLU", "Sigmoid"]
    assert losses.__all__ == ["softmax_crossentropy_with_logits", "softmax"]
    assert training.__all__ == ["forward", "predict", "train", "train_network"]
    assert utils.__all__ == ["set_random_seed", "print_network_architecture"]


def test_private_modules_are_not_exported():
    for name in ("_preprocessing", "_utils", "_metrics"):
        assert name not in simple_nn_utseus.__all__
    assert "_preprocessing" not in data.__all__
    assert "_utils" not in layers.__all__
    assert "_metrics" not in training.__all__


def test_explicit_imports_resolve():
    assert load_mnist_from_csv is simple_nn_utseus.load_mnist_from_csv
    assert Dense is simple_nn_utseus.Dense
    assert Layer is simple_nn_utseus.Layer
    assert ReLU is simple_nn_utseus.ReLU
    assert Sigmoid is simple_nn_utseus.Sigmoid
    assert softmax is simple_nn_utseus.softmax
    assert softmax_crossentropy_with_logits is (
        simple_nn_utseus.softmax_crossentropy_with_logits
    )
    assert forward is simple_nn_utseus.forward
    assert predict is simple_nn_utseus.predict
    assert train is simple_nn_utseus.train
    assert train_network is simple_nn_utseus.train_network
    assert set_random_seed is simple_nn_utseus.set_random_seed
    assert print_network_architecture is simple_nn_utseus.print_network_architecture
