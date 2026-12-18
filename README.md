# simple_nn_utseus

Session 6 · Practice 1 · Python packaging

`simple_nn_utseus` is a small, educational neural-network library implemented
from scratch with NumPy. It is the packaged version of the single-file
`code-my_nn.py` training script and was built to practise modern Python
packaging (PEP 517/518/621).

The package supports loading MNIST from CSV, building a network from `Dense`
and `ReLU` layers, computing softmax cross-entropy loss, and training with
full-batch gradient descent.

## Project layout

```
simple_nn_utseus/
├── simple_nn_utseus/            # installable package
│   ├── __init__.py              # top-level public API
│   ├── py.typed                 # inline type-hint marker
│   ├── data/                    # MNIST loading + internal preprocessing
│   ├── layers/                  # Layer, Dense, ReLU, Sigmoid
│   ├── losses/                  # softmax and cross-entropy
│   ├── training/                # forward, predict, train, train_network
│   └── utils/                   # seeding and architecture helpers
├── tests/                       # pytest test-suite
├── examples/                    # runnable usage examples
├── pyproject.toml               # package metadata and build configuration
├── LICENSE                      # MIT license
├── .flake8                      # linter configuration
└── .gitignore
```

## Installation

Clone the repository and install it from the project root:

```bash
git clone https://github.com/wjk3645-lab/simple_nn_utseus.git
cd simple_nn_utseus

# Editable install: later edits to the source take effect immediately.
python -m pip install -e .

# Editable install with development tools (pytest, linters, build, twine).
python -m pip install -e ".[dev]"
```

Editable mode links the installed package to this source tree instead of
copying files, which is convenient while developing.

Verify that the installation works:

```bash
python -c "import simple_nn_utseus as nn; print(nn.__version__)"
python -c "from simple_nn_utseus import Dense, ReLU, load_mnist_from_csv; print('OK')"
```

## MNIST data

The CSV files are course-provided data and are not committed to this
repository. Download `mnist_train.csv` and `mnist_test.csv` from the
[course practice directory](https://gitee.com/lundechen/data_engineering_master_2026_fall/tree/master/session-6/practice-1-with-python-packaging)
and place them at the repository root, next to `pyproject.toml`. The loader
accepts both the course CSVs with a `label` header and headerless CSVs.

## Quick start

```python
from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    print_network_architecture,
    set_random_seed,
    train_network,
)

set_random_seed(42)
X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
    "mnist_train.csv", "mnist_test.csv", val_split=0.1
)

network = [
    Dense(784, 128, learning_rate=0.1),
    ReLU(),
    Dense(128, 64, learning_rate=0.1),
    ReLU(),
    Dense(64, 10, learning_rate=0.1),
]

print_network_architecture(network)
train_network(network, X_train, y_train, X_val, y_val, num_epochs=50)
```

Run the packaged example, which resolves the CSV files from this directory
automatically:

```bash
python examples/train_mnist_example.py --epochs 10
```

## Public API and import styles

The package is organised into subpackages, and every `__init__.py` explicitly
declares its public API with `__all__`:

```python
# 1. Recommended: top-level package
from simple_nn_utseus import Dense, ReLU, load_mnist_from_csv, train_network

# 2. Subpackage
from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.data import load_mnist_from_csv

# 3. Specific module
from simple_nn_utseus.layers.dense import Dense
from simple_nn_utseus.layers.activation import ReLU

# 4. Whole subpackage
import simple_nn_utseus.layers as layers
network = [layers.Dense(784, 64), layers.ReLU()]
```

Modules whose names start with `_` (`_preprocessing.py`, `_utils.py`,
`_metrics.py`) are internal implementation details. They are not listed in
`__all__` and are not re-exported at the top level. As the tutorial explains,
the underscore is a convention: `from simple_nn_utseus.layers import _utils`
is still technically possible, but user code should not depend on it.

## Tests

```bash
python -m pytest                  # all tests
python -m pytest -v               # verbose
python -m pytest --cov=simple_nn_utseus --cov-report=term-missing
```

The suite contains 27 tests covering layer math, forward/backward training
helpers, loss decrease during training, and CSV loading (including
normalization and the validation split) using synthetic data.

Optional development checks (installed through the `dev` extra):

```bash
python -m black --check simple_nn_utseus tests examples
python -m flake8 simple_nn_utseus tests examples
python -m mypy simple_nn_utseus
```

## Building a distribution

The guide describes PyPI publishing as an optional, conceptual step. To build
the source distribution and wheel locally:

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
```

The artifacts are written to `dist/`. Do not upload an educational package
to PyPI unless it is genuinely useful and you intend to maintain it.

## License

MIT. See [LICENSE](LICENSE).
