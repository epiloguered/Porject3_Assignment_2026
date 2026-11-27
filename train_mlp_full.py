"""Train the MLP on the full MNIST training split and select by validation accuracy."""

import argparse

from full_training import SequentialBatches, full_training_main, train_full, training_parser
from mlp import BASELINE_HIDDEN_SIZE, MLP
from mnist_data import CLASS_COUNT, DEFAULT_SEED, load_mnist


def _run(options: argparse.Namespace) -> None:
    dataset = load_mnist(options.data_dir, "train")
    architecture = (dataset.rows * dataset.columns, BASELINE_HIDDEN_SIZE, CLASS_COUNT)
    model = MLP(*architecture, seed=DEFAULT_SEED)
    config = {"architecture": architecture, "activation": "sigmoid"}
    description = f"MLP {' -> '.join(map(str, architecture))}"
    train_full(SequentialBatches(dataset, model), options, description, config)


def main() -> None:
    full_training_main(training_parser(__doc__, learning_rate=0.8), _run)


if __name__ == "__main__":
    main()
